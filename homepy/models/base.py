#   Copyright 2026 F. Hoffmann-La Roche Ltd and PyMC Labs.
#   SPDX-License-Identifier: Apache-2.0
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

import json
import logging
import warnings
from collections import namedtuple
from copy import copy
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import xarray as xr
from fastprogress import progress_bar as _progress_bar
from matplotlib import pyplot as plt
from pymc.distributions.moments.means import mean
from pymc.sampling import compile_forward_sampling_function
from pymc.sampling.forward import _build_constant_data
from pymc.util import point_wrapper
from pytensor import tensor as pt
from pytensor.compile import SharedVariable
from pytensor.tensor.variable import TensorVariable

from homepy.xarray_utils import read_from_netcdf, save_to_netcdf

try:
    import dask
    import dask.array

    dask_available = True
except ImportError:
    dask_available = False


from homepy.blocks.base import (
    MethodNotImplementedError,
    ModelBlock,
    SortNestedHierarchies,
)
from homepy.nested_hierarchy_utils import ROOT_LEVEL, DimName, NestedHierarchy
from homepy.pytensorf import clone_replace_rv_consistent, resampled_as_non_centered

__all__ = ["Model"]

_log = logging.getLogger("homepy")


def _try_json_dumps(file):
    try:
        return json.dumps(file)
    except Exception as exc:
        warnings.warn(
            "Could not convert config dict to json format. It will not be stored as an "
            f"attribute of the inference data.\n Error: {exc}",
            UserWarning,
        )
        return "{}"


random_effect_key = namedtuple("RandomEffectKey", ["block", "rv_kind", "level"])


class Model:
    def __init__(self, blocks_config, *, data=None, config=None, **kwargs):
        # Save these arguments so that we can easily copy the Model class
        self._blocks_config = copy(blocks_config)
        self._kwargs = copy(kwargs)

        self.config = config
        self.data = data
        blocks = list(blocks_config.values())
        if any(not issubclass(block, ModelBlock) for block in blocks):
            raise TypeError("All blocks must be ModelBlock subclasses")
        self.blocks: List[ModelBlock] = [
            block(data=data, config=config, config_key=config_key)
            for config_key, block in blocks_config.items()
        ]
        self.model = pm.Model(**kwargs)
        self.preprocessed_data = self.preprocess_data(data=data, config=config)
        self.nested_hierarchies = self.get_nested_hierarchies(
            data=self.preprocessed_data, config=self.config
        )
        self.hierarchy = NestedHierarchy(
            self.preprocessed_data, self.nested_hierarchies
        )
        inputs = self.make_latent_rvs(data=self.preprocessed_data, config=config)
        self.make_observations(inputs, data=self.preprocessed_data, config=config)

    def sample_prior_predictive(self, *args, **kwargs):
        with self:
            idata = pm.sample_prior_predictive(*args, **kwargs)
        idata.prior.attrs["config"] = _try_json_dumps(self.config)
        return idata

    def fit(self, *args, sample_gpu=False, **kwargs):
        with self:
            idata_kwargs = kwargs.setdefault("idata_kwargs", {})
            idata_kwargs.setdefault("log_likelihood", False)
            if not sample_gpu:
                idata = pm.sample(*args, **kwargs)
            else:
                kwargs.setdefault("chain_method", "vectorized")
                kwargs.setdefault("postprocessing_backend", "cpu")
                from pymc.sampling.jax import sample_numpyro_nuts

                idata = sample_numpyro_nuts(*args, **kwargs)
        idata.posterior.attrs["config"] = _try_json_dumps(self.config)
        return idata

    def _find_group_related_rvs(
        self, resample_groups: Union[Dict, Sequence[Dict]]
    ) -> Tuple[str]:
        """Find which RVs should be resampled if we want to resample a given group in the dataset"""

        if isinstance(resample_groups, dict):
            resample_groups = [resample_groups]

        group_related_rv_names = set()
        for resample_group in resample_groups:
            for resample_group_level in resample_group:
                if resample_group_level not in self.hierarchy.levels:
                    raise ValueError(
                        f"Supplied an unknown resample group level: {resample_group_level}. "
                        f"Known levels are {list(self.hierarchy.levels)}"
                    )
            resampled_dim_names = [
                dim_name
                for dim_name, group in self.hierarchy.dims_to_level_groups.items()
                if all(group.get(k, None) == str(v) for k, v in resample_group.items())
            ]
            parent_dims = {
                self.hierarchy.dim_name_to_node[dim_name].parent_dim
                for dim_name in resampled_dim_names
            }

            rv_names = [
                rv.name
                for dim_rvs in self.level_grouped_rvs_per_block.values()
                for dim_name, rv in dim_rvs
                if dim_name in resampled_dim_names
                or len(parent_dims & set(self.model.named_vars_to_dims[rv.name])) > 0
            ]
            group_related_rv_names = group_related_rv_names.union(set(rv_names))

        return tuple(sorted(group_related_rv_names))

    def get_var_names_to_resample(
        self,
        idata: xr.DataTree,
        resample_groups: Optional[Sequence[Dict]] = None,
        var_names: Optional[Sequence[str]] = None,
    ):
        if var_names is None:
            model_observations = [rv.name for rv in self.model.observed_RVs]
            var_names = tuple(
                sorted(set(list(idata.observed_data.data_vars) + model_observations))
            )
        changed_size_var_names = []
        rv_shapes = {
            rv.name: rv.shape for rv in self.model.basic_RVs + self.model.deterministics
        }
        shapes_eval = dict(
            zip(
                rv_shapes,
                pytensor.function([], list(rv_shapes.values()), mode="FAST_COMPILE")(),
            )
        )
        for name, vals in idata.posterior.data_vars.items():
            try:
                shape = tuple(shapes_eval[name])
            except KeyError:
                continue
            if vals.shape[-len(shape) :] != shape:
                changed_size_var_names.append(name)
        var_names = tuple(sorted(set(var_names + tuple(changed_size_var_names))))
        if resample_groups is not None:
            new_var_names = self._find_group_related_rvs(resample_groups)
            var_names = tuple(sorted(set(var_names + new_var_names)))
        return var_names

    def sample_posterior_predictive(
        self,
        idata,
        *args,
        resample_groups: Optional[Sequence[Dict]] = None,
        var_names: Optional[Sequence[str]] = None,
        **kwargs,
    ):
        var_names = self.get_var_names_to_resample(
            idata=idata, resample_groups=resample_groups, var_names=var_names
        )

        with self:
            # PyMC >= 6 distinguishes between ``var_names`` (variables to return)
            # and ``sample_vars`` (variables to re-sample). We want the old
            # ``var_names`` behavior of PyMC 5, where the selected variables were
            # resampled instead of being taken from the trace.
            idata = pm.sample_posterior_predictive(
                idata,
                *args,
                sample_vars=var_names,
                **kwargs,
            )
        idata.posterior_predictive.attrs["config"] = _try_json_dumps(self.config)
        return idata

    def batched_sample_posterior_predictive(
        self,
        idata,
        *,
        batch_size=30,
        resample_groups=None,
        var_names=None,
        extend_inferencedata=False,
        predictions=False,
        idata_kwargs=None,
        compile_kwargs=None,
    ):
        if not dask_available:
            raise RuntimeError(
                "You must install dask before being able to run the "
                "batched_sample_posterior_predictive function"
            )
        if idata_kwargs is None:
            idata_kwargs = {}
        else:
            idata_kwargs = idata_kwargs.copy()
        if "coords" not in idata_kwargs:
            idata_kwargs["coords"] = {}

        sdata = idata.posterior.dataset.stack(stacked=["chain", "draw"])
        for k, v in sdata.data_vars.items():
            sdata[k] = v.transpose(*("stacked", *v.dims[:-1]))
        nsamples = sdata.stacked.size
        # Trying to reshape the ppc draws from to get the posterior's chain and draw shapes
        # can interfere with the dask chunk sizes and lead to out of memory issues
        idata_kwargs["coords"].setdefault("draw", range(nsamples))
        idata_kwargs["coords"].setdefault("chain", range(1))
        batches = [
            range(batch_size * i, min([batch_size * (i + 1), nsamples]))
            for i in range(int(np.ceil(nsamples / batch_size)))
        ]
        var_names = self.get_var_names_to_resample(
            idata=idata, resample_groups=resample_groups, var_names=var_names
        )

        outputs = [self.model[var_name] for var_name in var_names]
        vars_in_trace = [self.model[var_name] for var_name in sdata.data_vars]
        if compile_kwargs is None:
            compile_kwargs = {}
        compile_kwargs.setdefault("allow_input_downcast", True)
        compile_kwargs.setdefault("accept_inplace", True)

        trace_constant_data: Dict[str, np.ndarray] = {}
        if "constant_data" in idata.children:
            trace_constant_data.update(
                {str(k): v.data for k, v in idata.constant_data.items()}
            )
        idata_coords = {key: v.data for key, v in idata.posterior.coords.items()}
        if "observed_data" in idata.children:
            idata_coords.update(
                {key: v.data for key, v in idata.observed_data.coords.items()}
            )
        if "constant_data" in idata.children:
            idata_coords.update(
                {key: v.data for key, v in idata.constant_data.coords.items()}
            )

        constant_data = _build_constant_data(
            trace_constant_data, idata_coords, self.model
        )

        _sample_fn, volatile_basic_rvs = compile_forward_sampling_function(
            outputs=outputs,
            vars_in_trace=vars_in_trace,
            basic_rvs=self.model.basic_RVs,
            constant_data=constant_data,
            # In PyMC < 6, output variables were always considered volatile and
            # were thus resampled. PyMC >= 6 requires this to be explicit.
            volatile_vars=set(outputs),
            **compile_kwargs,
        )
        sample_fn = point_wrapper(_sample_fn)
        _log.info(
            f"Sampling: {list(sorted(volatile_basic_rvs, key=lambda var: var.name))}"
        )

        def _sample_posterior_predictive(sdata, batch):
            point_list = [
                {k: v.data for k, v in sdata.isel(stacked=stacked).data_vars.items()}
                for stacked in batch
            ]

            return [
                np.asarray(values)[None, ...]
                for values in zip(*[sample_fn(**point) for point in point_list])
            ]

        sample_posterior_predictive = dask.delayed(
            _sample_posterior_predictive,
            name="sample_posterior_predictive",
            pure=True,
            nout=len(var_names),
            traverse=False,
        )
        vars_with_fetchable_shapes = {
            i.name
            for i in _sample_fn.maker.fgraph.inputs
            if not isinstance(i, SharedVariable)
        }

        support_shapes = [
            self.model[var_name].shape.eval()
            if var_name not in vars_with_fetchable_shapes
            else sdata[var_name].shape[1:]  # Skip stacked dimension
            for var_name in var_names
        ]
        dtypes = [self.model[var_name].dtype for var_name in var_names]
        ppc_trace: Dict[str, Any] = {var_name: [] for var_name in var_names}
        for batch in batches:
            ppcs = sample_posterior_predictive(sdata, batch)
            for ppc, var_name, support_shape, dtype in zip(
                ppcs, var_names, support_shapes, dtypes
            ):
                ppc_trace[var_name].append(
                    dask.array.from_delayed(
                        ppc, shape=(1, len(batch), *support_shape), dtype=dtype
                    )
                )

        for var_name, ppc_seq in ppc_trace.items():
            vals = dask.array.concatenate(ppc_seq, axis=1)
            ppc_trace[var_name] = vals

        ikwargs: Dict[str, Any] = dict(model=self.model, **idata_kwargs)
        if predictions:
            if extend_inferencedata:
                ikwargs.setdefault("idata_orig", idata)
                ikwargs.setdefault("inplace", True)
            return pm.predictions_to_inference_data(ppc_trace, **ikwargs)
        converter = pm.backends.arviz.DataTreeConverter(
            posterior_predictive=ppc_trace, **ikwargs
        )
        converter.nchains = 1
        converter.ndraws = nsamples
        idata_pp = converter.to_inference_data()
        if extend_inferencedata:
            idata.update(idata_pp)
            return idata
        return idata_pp

    def preprocess_data(self, *, data=None, config=None):
        for block in self.blocks:
            try:
                data = block.preprocess_data(data=data, config=config)
            except MethodNotImplementedError:
                pass
        return data

    def make_latent_rvs(self, *, data=None, config=None):
        with self.model:
            mus = []
            for block in self.blocks:
                try:
                    mu = block.make_latent_rvs(data=data, config=config)
                    mus.append(mu)
                except MethodNotImplementedError:
                    mus.append(None)
            return mus

    def make_observations(self, inputs, *, data=None, config=None):
        with self.model:
            for block in self.blocks:
                try:
                    block.make_observations(inputs, data=data, config=config)
                except MethodNotImplementedError:
                    pass

    def make_summaries(self, idata, *, selected_summaries=None, config=None):
        if config is None:
            config = {}
        summaries = {}
        if selected_summaries is None:
            selected_summaries = {}
        for block in self.blocks:
            s = block.make_summaries(
                idata,
                selected_summaries=selected_summaries.get(block.config_key, None),
                config=config.get(block.config_key, None),
            )
            if s:
                summaries[block.config_key] = s
        return summaries

    def make_plots(self, idata, *, selected_plots=None, config=None):
        if config is None:
            config = {}
        plots = {}
        if selected_plots is None:
            selected_plots = {}
        for block in self.blocks:
            p = block.make_plots(
                idata,
                selected_plots=selected_plots.get(block.config_key, None),
                config=config.get(block.config_key, None),
            )
            if p:
                plots[block.config_key] = p
        if "predictions" in selected_plots:
            plots["predictions"] = self.plot_predictions(
                idata, **config.get("predictions", {})
            )
        return plots

    def get_predictions_data(
        self,
        idata,
        *,
        var_name: Optional[str] = None,
        depth: Optional[int] = None,
        level: Optional[Any] = None,
        selected: Optional[Dict[str, Any]] = None,
        num_pp_samples=100,
        time_column="bins",
    ):
        if depth is not None and level is not None:
            raise ValueError("Can only specify one of depth and level")
        if depth is None and level is None:
            depth = 1
        elif level is not None:
            depth = self.hierarchy.level_depth[level]

        if "posterior_predictive" not in idata:
            raise ValueError(
                "No posterior_predictive group found in the supplied inference data. "
                "Please, draw posterior predictive samples first either with either"
                "sample_posterior_predictive or batched_sample_posterior_predictive."
            )

        if var_name is None:
            var_name = self.model.observed_RVs[0].name

        # Get preprocessed data
        data = self.preprocessed_data
        # Get data hierarchy

        temp = self.hierarchy.query_dim_names_and_observations(
            selected=selected,
            depth=depth,
            level=level,
        )
        selected_dimensions = list(temp)
        observation_indexes = list(temp.values())
        if selected_dimensions[0] in [ROOT_LEVEL, None]:
            selected_dimensions = ["all"]

        # Prepare the plot groups
        plot_groups = xr.DataArray(
            np.full(len(idata.posterior_predictive.observation), "", dtype="O"),
            coords={"observation": idata.posterior_predictive.observation},
            dims="observation",
        )
        plot_group_labels = []
        for dim_name, inds in zip(selected_dimensions, observation_indexes):
            if depth == self.hierarchy.depth or depth < 2:
                value = dim_name
            else:
                value = "_".join(dim_name.split("_")[:-1])
            plot_groups[inds] = value
            plot_group_labels.append(value)

        # Assign the plot group coordinates to the DataArrays
        predictions = idata.posterior_predictive[var_name].assign_coords(
            plot_group=plot_groups,
            bins=xr.DataArray(
                data.bins.values,
                coords={"observation": idata.posterior_predictive.observation},
                dims="observation",
            ),
        )
        observations = idata.observed_data[var_name].assign_coords(
            plot_group=plot_groups,
            bins=xr.DataArray(
                data[time_column].values,
                coords={"observation": idata.posterior_predictive.observation},
                dims="observation",
            ),
        )

        # Take the mean across observations of the same plot group
        reduced_predictions = []
        reduced_observations = []

        for plot_group in plot_group_labels:
            reduced_predictions.append(
                predictions.sel(observation=predictions.plot_group == plot_group)
                .groupby("bins")
                .mean("observation")
                .expand_dims(plot_group=[plot_group])
            )
            reduced_observations.append(
                observations.sel(observation=observations.plot_group == plot_group)
                .groupby("bins")
                .mean("observation")
                .expand_dims(plot_group=[plot_group])
            )
        reduced_predictions = xr.concat(reduced_predictions, dim="plot_group")
        reduced_observations = xr.concat(reduced_observations, dim="plot_group")

        # Get numpy arrays if the predictions are in dask
        if not isinstance(reduced_predictions.data, np.ndarray):
            expected, samples = dask.compute(
                reduced_predictions.mean(["chain", "draw"]),
                reduced_predictions.stack(samples=["chain", "draw"]).isel(
                    samples=slice(None, num_pp_samples, None)
                ),
                scheduler="single-threaded",
            )
        else:
            expected, samples = (
                reduced_predictions.mean(["chain", "draw"]),
                reduced_predictions.stack(samples=["chain", "draw"]).isel(
                    samples=slice(None, num_pp_samples, None)
                ),
            )
        return expected, samples, reduced_observations

    def plot_predictions(
        self,
        idata,
        *,
        var_name=None,
        depth: Optional[int] = None,
        level: Optional[Any] = None,
        selected: Optional[Dict[str, Any]] = None,
        num_pp_samples=100,
        axes_height=3,
        axes_width=3.5,
    ):
        expected, samples, reduced_observations = self.get_predictions_data(
            idata,
            var_name=var_name,
            depth=depth,
            level=level,
            selected=selected,
            num_pp_samples=num_pp_samples,
        )

        plot_groups = expected.plot_group
        features = expected.feature
        fig, axs = plt.subplots(
            len(plot_groups),
            len(features),
            figsize=(axes_width * len(features), axes_height * len(plot_groups)),
            sharex="col",
            sharey="col",
        )

        axs = np.asarray(axs)
        if len(features) == 1:
            axs = axs[..., None]
        if len(plot_groups) == 1:
            axs = axs[None, ...]
        for row, plot_group in enumerate(plot_groups):
            for col, feature in enumerate(features):
                ax = axs[row, col]
                mu = expected.sel(plot_group=plot_group, feature=feature)
                pp = samples.sel(plot_group=plot_group, feature=feature)
                obs = reduced_observations.sel(plot_group=plot_group, feature=feature)
                ax.plot(pp.bins, pp.to_numpy(), color="C0", linestyle="-", alpha=0.1)
                ax.plot(mu.bins, mu, color="C1", linestyle="--")
                ax.plot(obs.bins, obs, color="k")
                if row == 0 and col == 0:
                    ax.legend(
                        [
                            plt.Line2D([], [], ls="-", color="C0"),
                            plt.Line2D([], [], ls="--", color="C1"),
                            plt.Line2D([], [], ls="-", color="k"),
                        ],
                        [
                            "Posterior predictive samples",
                            "Expected value",
                            "Observation",
                        ],
                        fontsize=9,
                    )
                if row == 0:
                    ax.set_title(feature.data)
                if col == 0:
                    ax.set_ylabel(plot_group.data)
        fig.tight_layout()
        return axs

    def __enter__(self):
        return self.model.__enter__()

    def __exit__(self, *exc):
        return self.model.__exit__(*exc)

    def get_nested_hierarchies(self, data=None, config=None):
        if data is None:
            data = self.data
        if config is None:
            config = self.config
        sorter = [
            block for block in self.blocks if isinstance(block, SortNestedHierarchies)
        ]
        if len(sorter) > 0:
            nested_hierarchies = sorter[0].get_nested_hierarchies(
                data=data, config=config
            )
        else:
            nested_hierarchies = SortNestedHierarchies.infer_nested_hierarchies(
                data=data, config=config
            )
        return nested_hierarchies

    @property
    def level_grouped_rvs_per_block(
        self,
    ) -> Dict[random_effect_key, List[Tuple[DimName, TensorVariable]]]:
        """Get a mapping between ``random_effect_key`` and the list of dimension name, random
        variable tuples created at each level.
        """
        random_effects = {}
        for block in self.blocks:
            block_random_effects = block.level_random_effects
            if block_random_effects is None:
                continue
            for kind, level_random_effects in block_random_effects.items():
                for level, random_effect_rvs in level_random_effects.items():
                    if len(random_effect_rvs) > 0:
                        random_effects[
                            random_effect_key(block.config_key, kind, level)
                        ] = random_effect_rvs
        return random_effects

    def get_random_effects_rvs(
        self, random_effects: List[str]
    ) -> Dict[random_effect_key, List[Tuple[DimName, TensorVariable]]]:
        """Get a mapping between ``random_effect_key`` and the list of dimension name, random
        variable tuples created at each level that is considered a random effect.
        """
        for random_effect in random_effects:
            if random_effect not in self.hierarchy.levels:
                raise ValueError(
                    f"The supplied random effect '{random_effect}' is not present in the hierarchy "
                    f"tree. The following levels are defined: {list(self.hierarchy.levels)}."
                )
        return {
            k: v
            for k, v in self.level_grouped_rvs_per_block.items()
            if k.level in random_effects
        }

    def get_observed_means(self) -> Dict[str, TensorVariable]:
        """Get a mapping between the observed random variable names and their mean."""
        means = {}
        for rv in self.model.observed_RVs:
            means[rv.name] = mean(rv)
        return means

    def implied_fixed_effects(self, random_effects: List[str]) -> List[str]:
        """Get the list of implied fixed effects depending on the desired random effects.

        Parameters
        ----------
        random_effects : List[str]
            A list of level names of the hierarchy tree that should be considered random effects.

        Returns
        -------
        fixed_effects : List[str]
            The list of level names in the hierarchy tree that are above the shallowest supplied
            random effect.

        Raises
        ------
        ValueError:
            When any of the supplied entries of the ``random_effects`` list is not in the known
            nested hierarchy levels, i.e. ``self.hierarchy.nested_hierarchies``.

        Notes
        -----
        This function treats the supplied random effects list as an indirect way of stating a cutoff
        depth in the hierarchy tree between the fixed effects and random effects. For example, if
        the known levels are ``["A", "B", "C", "D"]``, and you call this function with
        ``random_effects=["C"]``, you will get the same fixed effects as if you had used
        ``random_effects=["C", "D"]``. This is because, the shallowest random effect in the
        hierarchy tree (in this case ``"C"``) will be used to determine a cutoff between the fixed
        effects and the random effects. If the implied random effects don't match the supplied
        ``random_effects`` parameter (e.g. when the call was made using ``random_effects=["C"]``),
        a warning is issued.
        """
        nested_hierarchies = self.hierarchy.nested_hierarchies
        for random_effect in random_effects:
            if random_effect not in nested_hierarchies:
                raise ValueError(
                    f"Unknown random effect: {random_effect}. Known potential random effects are: "
                    f"{nested_hierarchies}"
                )
        if len(random_effects) == 0:
            return nested_hierarchies
        random_effects_cutoff = min(nested_hierarchies.index(n) for n in random_effects)
        _random_effects = nested_hierarchies[random_effects_cutoff:]
        if set(random_effects) != set(_random_effects):
            warnings.warn(
                "The random effects for the expected observations method operate like a cutoff. "
                "All levels of the hierarchy tree that are at a greater depth than the shallowest "
                "random_effect entry supplied are considered to be random.\n"
                f"As a consequence, the random effect levels will be taken as {_random_effects} "
                f"instead of the supplied {random_effects}."
            )
            random_effects = _random_effects
        return nested_hierarchies[:random_effects_cutoff]

    def get_fixed_effect_observations(
        self,
        data: pd.DataFrame,
        fixed_effects: List[str],
        long_term_column: Optional[str],
        time_bins_column: str,
    ) -> Tuple[Dict[str, np.ndarray], pd.Series, np.ndarray]:
        """Find the row indexes that lead to the consistent time bins values for every fixed effect
        combination.

        The way in which this function works is by grouping the data by
        ``[long_term_column] + fixed_effects`` (aka, the fixed effect combinations) and then finding
        the values of the ``data[time_bins_column]`` that were seen in each group. The consistent
        time bins are those that are present in every group. This function will find the consistent
        time bins for every group, drop the duplicates and return the indexes in the original data
        ``DataFrame``

        Parameters
        ----------
        data : pandas.DataFrame
            The observed data
        fixed_effects : List[str]
            The list of columns in ``data`` that determine the fixed effects
        long_term_column : Optional[str]
            An optional column to add to the fixed effects combinations. If ``None`` or if the
            passed value is already in ``fixed_effects``, then the fixed effect combinations will
            simply be equal to ``fixed_effects``. If not, then the fixed effect combinations will be
            ``[long_term_column] + fixed_effects.
        time_bins_column : str
            The name of the column that holds the time bins.

        Returns
        -------
        fixed_effect_observations : pd.Series
            The indexes of the consistent time bins for each fixed effect combination. The fixed
            effect combinations are a ``MultiIndex`` and the values of the series is a numpy
            array.
        consistent_time_bins : np.ndarray
            The consistent time bins
        """
        if long_term_column is not None and long_term_column not in fixed_effects:
            columns = [long_term_column] + fixed_effects
        else:
            columns = fixed_effects
        if len(columns) == 0:
            temp = data.drop_duplicates([time_bins_column])[time_bins_column]
            consistent_time_bins = temp.values
            fixed_effect_observations = pd.Series(
                [np.asarray(temp.index)],
                index=pd.Index(["all_data"], name=None),
            )
            return fixed_effect_observations, consistent_time_bins

        temp = data.groupby([time_bins_column]).apply(lambda x: x[columns].index)
        temp2 = temp.transform(lambda x: len(x))
        consistent_time_bins = temp[temp2 == max(temp2)].index

        def get_consistent_time_bins(df):
            time_bins = df.drop_duplicates([time_bins_column])[time_bins_column]
            return time_bins[time_bins.isin(consistent_time_bins)].index

        fixed_effect_observations = (
            data.groupby(columns)
            .apply(get_consistent_time_bins)
            .transform(lambda x: np.asarray(x))
        )
        return fixed_effect_observations, np.asarray(consistent_time_bins)

    def expected_observations(
        self,
        idata: xr.DataTree,
        random_effects: List[str],
        long_term_column: Optional[str] = None,
        time_bins_column: str = "bins",
        progress_bar: bool = True,
        **kwargs,
    ) -> xr.Dataset:
        """Compute the model's expected observed values for all combinations of fixed effects given
        some inference results.

        Parameters
        ----------
        idata : xarray.DataTree
            A ``DataTree`` object that holds the inferred posterior of the model.
        random_effects : List[str]
            A list of the level names in the model's hierarchy tree that establish the cut between
            levels that are assumed to represent fixed effects and those that are assumed to
            represent random effects. The model will look at the levels defined in its hierarchy
            tree, the level with the smallest depth that is in the ``random_effects`` list will be
            the cutoff between the fixed and random effects. All levels with a smaller depth than
            the cutoff will be taken as fixed effects, and all levels with a depth greater or equal
            to the cutoff will be taken as random effects.
        long_term_column : Optional[str]
            In longitudinal studies, it might be relevant to split an effect also according to a
            long scale time variable that might have not been used in the hierarchy tree. This
            argument lets the users specify one column in the model's ``preprocessed_data`` that
            will be taken as an extra fixed effect factor. If the ``long_term_column`` was already
            included as a level in the model's hierarchy tree, then this argument is ignored. If
            ``long_term_column`` is ``None``, then only the fixed effect levels inferred from the
            hierarchy tree are used.
        time_bins_column : str
            The column name from the ``preprocessed_data`` model attribute that has the time bins of
            the observations. Expected observations will only be computed on time bins that were
            observed for every fixed effect combination. This greatly simplifies the comparison
            across fixed effect conditions.
        progress_bar : bool
            If ``True``, a progress bar will be rendered as the expected observations are computed
            for every point in ``idata.posterior``.
        Extra keywords
            Any other key word arguments are forwarded to
            ``pymc.sampling.compile_forward_sampling_function``. For example, you can specify that
            you want to get a callable that runs on jax by passing ``mode="JAX"``.

        Returns
        -------
        expected_observations : xarray.Dataset
            A dataset of the expected observations. This dataset will have one variable for each
            observed random variable defined in the model. The dataset's variable name will be the
            corresponding model's observed random variable name. The ``DataArray`` of each variable
            in the dataset will hold the expected value of the observation (taken as the observed
            random variable's distribution mean method), for:

            - each sample in the posterior (a stacked chain and draw ``MultiIndex``)
            - each dimension of the observed random variable (e.g. different observed features)
            - each time bin that was observed for every fixed effect combination
            - each fixed effect combination (a ``MultiIndex`` with the names of the fixed effect levels and their corresponding values)
            - two random effect conditions: within and between fixed effects

            The within fixed effects random effect condition represents the expected observations
            where the random effects are exactly equal across every fixed effect combination.
            The between fixed effects random effect condition represents the expected observations
            where the random effects are independent across fixed effect combinations. The former
            allows the users to compute treatment effects (how much do I expect some observations
            to change just by changing the treatment?), while the latter allows the user to compute
            markers to distinguish fixed effects (how much do I expect two randomly chosen
            representatives of two groups to differ in their activity?)
        """
        data = self.preprocessed_data

        # Determine the fixed_effects based on random_effects
        fixed_effects = self.implied_fixed_effects(random_effects)

        # Determine the time bins that are seen in all fixed effect combinations
        # find the slice of observations that lead to them and find the resample groups
        # that they imply
        fixed_effect_observations, consistent_time_bins = (
            self.get_fixed_effect_observations(
                data=data,
                fixed_effects=fixed_effects,
                long_term_column=long_term_column,
                time_bins_column=time_bins_column,
            )
        )

        # Tag the variables that must be resampled
        grouped_random_effects_rvs = self.get_random_effects_rvs(random_effects)

        # Get the expected observed values in the slice of observations
        means = self.get_observed_means()

        evaler = pm.util.point_wrapper(
            self.compile_between_and_within_subjects(
                list(means.values()),
                observation_indexes=fixed_effect_observations,
                idata=idata,
                grouped_random_effects_rvs=grouped_random_effects_rvs,
                **kwargs,
            )
        )

        # Draw the samples from the expected values
        points = idata.posterior
        results = {observed_rv: [] for observed_rv in means}
        sample_coord = pd.MultiIndex.from_product(
            [idata.posterior.chain.values, idata.posterior.draw.values],
            names=["chain", "draw"],
        )
        if progress_bar:
            it = _progress_bar(sample_coord)
        else:
            it = sample_coord
        for sample in it:
            point = {
                k: v
                for k, v in points.sel(
                    **dict(zip(sample_coord.names, sample))
                ).data_vars.items()
            }
            rv_values = evaler(**point)
            for rv_name, values in zip(means, rv_values):
                results[rv_name].append(values)

        # Convert the results to xarray.DataArray
        # Then concatenate the arrays across the fixed_effect dimension
        common_dims = ["sample", "fixed_effect", "random_effect", "bins"]
        observed_rv_core_dims = [
            list(self.model.named_vars_to_dims[rv.name][1:])
            for rv in self.model.observed_RVs
        ]
        dims = common_dims + list({d for dims in observed_rv_core_dims for d in dims})

        fixed_effect_coord = fixed_effect_observations.index
        if (
            not isinstance(fixed_effect_coord, pd.MultiIndex)
            and fixed_effect_coord.name is not None
        ):
            extra_coord = {
                fixed_effect_coord.name: ("fixed_effect", fixed_effect_coord.values)
            }
            fixed_effect_coord.name = "fixed_effect"
        else:
            extra_coord = {}
        common_coords = dict(
            sample=sample_coord,
            fixed_effect=fixed_effect_coord,
            random_effect=["within", "between"],
            bins=consistent_time_bins,
        )
        coords = dict(
            **common_coords,
            **{dim: list(self.model.coords[dim]) for dim in dims[4:]},
            **extra_coord,
        )
        return xr.Dataset(
            data_vars={
                rv_name: xr.DataArray(
                    np.asarray(samples),
                    coords=dict(
                        **common_coords,
                        **{dim: list(self.model.coords[dim]) for dim in rv_core_dims},
                        **extra_coord,
                    ),
                    dims=common_dims + rv_core_dims,
                )
                for (rv_name, samples), rv_core_dims in zip(
                    results.items(), observed_rv_core_dims
                )
            },
            coords=coords,
        )

    def compile_between_and_within_subjects(
        self,
        means: List[TensorVariable],
        grouped_random_effects_rvs: Dict[random_effect_key, List[TensorVariable]],
        observation_indexes: Sequence[np.ndarray],
        idata: xr.DataTree,
        **kwargs,
    ) -> Callable[..., Union[np.ndarray, List[np.ndarray]]]:
        """Compile a PyTensor function that computes the expected means on the desired observation
        indexes replacing the random effects to enable both within and between condition
        comparisons.

        Parameters
        ----------
        means : List[TensorVariable]
            The list of expected observations tensor variable for each observed random variable.
        grouped_random_effects_rvs : Dict[random_effect_key, List[TensorVariable]]
            The groups of random effect random variables as outputed by ``get_random_effects_rvs``.
        observation_indexes : List[numpy.ndarray]
            The list of observed indexes from the ``means`` tensor to take for every fixed effect
            combination.
        idata : xarray.DataTree
            A ``DataTree`` object that holds the inferred posterior of the model.
        Extra keywords
            Any other key word arguments are forwarded to
            ``pymc.sampling.compile_forward_sampling_function``. For example, you can specify that
            you want to get a callable that runs on jax by passing ``mode="JAX"``.

        Returns
        -------
        function : Callable[..., Union[np.ndarray, List[np.ndarray]]]
            A function that ingests points from the ``DataTree`` posterior and returns a tuple.
            Each entry corresponds to the expected observation for each observed random variable.
            The returned arrays will have shape ``(len(observation_indexes), 2, n_time_bins, ...)``.
            The first axis represents the random effect (within or between fixed effects),
            the second axis represents the combinations of fixed effects, the third axis represents
            the time bins, and the other axis are the core dimensions of the observed random
            variable.
        """
        # Now comes the very hot boilerplate code!!
        # We need to draw posterior predictive samples for the means tensors under two
        # conditions: 1) when we resample the random effects variables, and 2) when we
        # set the random effects to a common random variable.
        # To be able to do the second point, we need to convert the centered parametrized
        # random variables to the non-centered parametrization. That will allow us to set
        # the random effects fluctuations to a common RV easily with something like a clone
        # replacement.
        # We will convert from the centered to the non-centered parametrization with a
        # PyTensor rewrite. Since we don't want to change the underlying model object, we
        # will have to work on a cloned version of it. Working with a clone of the model
        # will force us to jump through a few hoops to get the cloned version of the
        # basic_RVs and the free_RVs.

        # We will start by cloning the means tensors
        resampled_vars = [
            [rv for _, rv in group] for group in grouped_random_effects_rvs.values()
        ]
        # Keep ownerless inputs (shared data, dim lengths, rng states) un-cloned.
        # PyMC >= 6 matches constant_data by variable identity, so cloned shared
        # dim-length variables would be treated as volatile and force every
        # dependent variable to be resampled instead of read from the trace.
        clone_map = pytensor.graph.basic.clone_get_equiv(
            [], means, copy_inputs=False, copy_orphans=False
        )
        means = [clone_map[m] for m in means]
        free_RVs = [clone_map[rv] for rv in self.model.free_RVs if rv in clone_map]

        # Now we change the parametrization inplace from centered to non-centered
        # If the parametrization does in fact change, we need to say that there will be new
        # RVs to resample
        means, free_RVs, resampled_vars = resampled_as_non_centered(
            outputs=means, resampled_vars=resampled_vars, free_RVs=free_RVs
        )
        resampled_var_names = [rv.name for rvs in resampled_vars for rv in rvs]
        means_between_subjects = [
            pt.stack([mean[v] for v in observation_indexes], axis=0) for mean in means
        ]
        basic_RVs = free_RVs + [
            clone_map[rv] for rv in self.model.observed_RVs if rv in clone_map
        ]

        # Initialize the replacements dictionary to be able to compute the effect_size
        # in the absence of random effects
        replace = {}
        for (_, rv_info), rv_group in zip(
            grouped_random_effects_rvs.items(), resampled_vars
        ):
            # Get the RV to analyse the dimension information
            rv0 = rv_group[0]
            rv0 = clone_map.get(rv0, rv0)
            try:
                rv_dims = self.model.named_vars_to_dims[rv0.name]
            except KeyError:
                # The rv might have been renamed due to non centering
                if rv0.name.endswith("_raw"):
                    rv_dims = self.model.named_vars_to_dims.get(rv0.name[:-4], None)
            size = list(rv0.shape)
            for i, dim in enumerate(rv_dims):
                if (
                    dim == rv_info[0][0]
                ):  # The dim_name of the node matches the repetitions
                    size[i] = 1
            common_rv = pt.random.normal(0, 1, size=size, dtype=rv0.dtype)
            for rv in rv_group:
                rv = clone_map.get(rv, rv)
                assert rv.owner.op.ndim_supp == 0
                replace[rv] = pt.broadcast_to(
                    common_rv,
                    rv.shape,
                )

        # Now we get the names of the random variables and some of their cloned analogues
        model_vars = {n.name for n in self.model.free_RVs + self.model.deterministics}
        vars_in_trace = []
        for n in idata.posterior.data_vars:
            if n in model_vars and n not in resampled_var_names:
                matched_rvs = pytensor.graph.basic.get_var_by_name(means, n)
                if matched_rvs:
                    vars_in_trace.append(matched_rvs[0])

        # Clone the means with random effects but replace the random effects by zeros
        means_within_subjects = clone_replace_rv_consistent(
            means_between_subjects,
            free_RVs=free_RVs,
            replace=replace,
        )

        expected_values = [
            pt.stack([nrand, wrand], axis=1)
            for nrand, wrand in zip(
                means_within_subjects,
                means_between_subjects,
            )
        ]

        # Compile the forward sampling function that computes the expected values
        # The second argument that is returned by compile_forward_sampling_function
        # is the resampled variables, so we ignore it
        idata_coords = {key: v.data for key, v in idata.posterior.coords.items()}
        if "observed_data" in idata.children:
            idata_coords.update(
                {key: v.data for key, v in idata.observed_data.coords.items()}
            )
        if "constant_data" in idata.children:
            idata_coords.update(
                {key: v.data for key, v in idata.constant_data.coords.items()}
            )
        trace_constant_data = (
            {str(k): v.data for k, v in idata.constant_data.items()}
            if "constant_data" in idata.children
            else {}
        )
        constant_data = _build_constant_data(
            trace_constant_data, idata_coords, self.model
        )
        # Dims that are not present in the trace coords are assumed to not have
        # changed since inference. PyMC's _build_constant_data conservatively
        # treats their shared dim-length variables as volatile, which would
        # force every dependent variable to be resampled instead of being read
        # from the trace.
        for dim, length_var in self.model.dim_lengths.items():
            if dim not in idata_coords and isinstance(length_var, SharedVariable):
                constant_data.setdefault(length_var, int(length_var.get_value()))

        return compile_forward_sampling_function(
            expected_values,
            vars_in_trace=vars_in_trace,
            basic_rvs=basic_RVs,
            constant_data=constant_data,
            **kwargs,
        )[0]

    @staticmethod
    def save_expected_observations(
        expected_observations: xr.Dataset, path, *args, **kwargs
    ):
        """Save the expected observations dataset to a netcdf file.

        Parameters
        ----------
        expected_observations : xarray.Dataset
            The expected observations dataset as returned by the ``expected_observations`` ``Model``
            method.
        path
            The path onto which to save the ``Dataset``
        Other
            The other arguments and keyword arguments are passed to ``xarray.Dataset.to_netcdf``.
            Please refer to the xarray documentation for more information.

        Notes
        -----
        This is only needed until https://github.com/pydata/xarray/issues/1077 is fixed
        """
        return save_to_netcdf(expected_observations, path, *args, **kwargs)

    @staticmethod
    def load_expected_observations(path, *args, **kwargs) -> xr.Dataset:
        """Load the expected observations dataset from a netcdf file.

        Parameters
        ----------
        path
            The path from which to load the ``Dataset``
        Other
            The other arguments and keyword arguments are passed to ``xarray.load_dataset``.
            Please refer to the xarray documentation for more information.

        Returns
        -------
        expected_observations : xarray.Dataset
            The expected observations dataset as returned by the ``expected_observations`` ``Model``
            method.

        Notes
        -----
        This is only needed until https://github.com/pydata/xarray/issues/1077 is fixed
        """
        return read_from_netcdf(path, *args, **kwargs)
