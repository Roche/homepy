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

import ast
import itertools
import operator
import warnings
from typing import Any, Dict, Literal, Optional, Sequence, Tuple

import arviz as az
import arviz_stats  # noqa: F401 registers the azstats xarray accessor
import astunparse
import numpy as np
import pandas as pd
import pymc as pm
import xarray as xr
from matplotlib import pyplot as plt
from pandas import DataFrame, Index
from pymc.model import Model
from pytensor import tensor as pt
from pytensor.tensor.variable import TensorVariable
from scipy import linalg

from homepy.blocks.base import ModelBlock
from homepy.blocks.distributions import HyperballUniform
from homepy.blocks.linear import _plot_dist_all
from homepy.nested_hierarchy_rvs import (
    ParametrizationType,
    RvsInLevelType,
    ScalesMapping,
    make_hierarchical_weights,
)
from homepy.nested_hierarchy_utils import ROOT_LEVEL, DimName, Indexes, NestedHierarchy
from homepy.utils import CenteredNormal, dims_to_tuple, make_sum_zero_hh

__all__ = [
    "WithinBlockGP",
    "WithinBlockCorrelatedGP",
    "WithinBlockLKJCorrelatedGP",
    "WithinBlockCorrelatedGPBase",
]


def make_centered_gp_eigendecomp(
    time: np.ndarray,
    kernel: pm.gp.cov.Covariance,
    variance_limit: float = 0.95,
    legacy_variance_limit_rule: bool = False,
    zerosum: bool = False,
) -> np.ndarray:
    """
    Decompose the GP into eigen values and eigen vectors.

    Parameters
    ----------
    time : np.ndarray
        Array containing the time points of observations.
    kernel : pymc.gp.cov.Covariance
        A function that computes the covariance matrix on the time vector.
    variance_limit : float, defaults to 0.95
        Controls how many of the eigen vectors of the GP are used. So, if
        ``variance_limit=1``, all eigen vectors are used.
    legacy_variance_limit_rule: bool, defaults to False
        Whether to use an older version of the variance limit, where less components
        tended to be introduced.
    zerosum : bool, default=False
        Constrain all basis functions to sum(basis) = 0.

    Notes
    -----
    Makes sure that the GP effect sums to zero across plots of each field.
    """

    ## Construct covariance matrix
    X = time[:, None]

    cov = kernel(X).eval()

    if zerosum:
        Q = make_sum_zero_hh(len(cov))
        D = np.eye(len(cov))
        D[0, 0] = 0

        # 1) Transform the covariance matrix so that the first entry
        # is the mean: A = Q @ cov @ Q.T
        # 2) Project onto the subspace without the mean: B = D @ A @ D
        # 3) Transform the result back to the original space: Q.T @ B @ Q
        cov = Q.T @ D @ Q @ cov @ Q.T @ D @ Q

    vals, vecs = linalg.eigh(cov)
    # with zerosum projection there appear eigenvalues close to zero. If there are any
    # np.sqrt(val) produces nans. This line removes zero eigenvalues and eigenvectors
    with np.errstate(invalid="ignore"):
        mask = np.isfinite(np.sqrt(vals))
    vals, vecs = vals[mask], vecs[:, mask]
    cutoff = ((vals[::-1].cumsum() / vals.sum()) >= variance_limit).nonzero()[0]
    if len(cutoff):
        n_eigs = cutoff[0]
    else:
        # Edge case where variances don't add up to `variance_limit`
        n_eigs = len(cov)

    if legacy_variance_limit_rule:
        # Due to how we are indexing, a value of zero would use all components
        n_eigs = max(n_eigs, 1)
        return vecs[:, -n_eigs:] * np.sqrt(vals[-n_eigs:])

    return vecs[:, -n_eigs - 1 :] * np.sqrt(vals[-n_eigs - 1 :])


def make_covariance_kernel(kernel_spec: str) -> pm.gp.cov.Covariance:
    operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
    }
    try:
        tree = ast.parse(kernel_spec, mode="eval").body
    except SyntaxError as e:
        raise SyntaxError(
            "Failed to parse the kernel spec string.\n"
            "The kernel covariance can be specified with a very restricted set of operations "
            "and features from the Python language. This failure could be due to a syntax "
            "error in your supplied spec, or it could be because you attempted to use Python "
            "features that are not allowed (e.g. import statements, using colons to introduce "
            " more than one statement)."
        ) from e

    def eval_(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            return operators[type(node.op)](eval_(node.left), eval_(node.right))
        elif isinstance(node, ast.UnaryOp):
            return operators[type(node.op)](eval_(node.operand))
        elif isinstance(node, ast.Call):
            if node.func.id in pm.gp.cov.__all__:
                return getattr(pm.gp.cov, node.func.id)(
                    *[eval_(arg) for arg in node.args],
                    **{karg.arg: eval_(karg.value) for karg in node.keywords},
                )
            else:
                message = "Kernel spec strings can only include calls to PyMC covariance kernels."
                message += (
                    f" The following call is not allowed: {astunparse.unparse(node)}."
                )
                raise ValueError(message)
        else:
            raise TypeError(
                "The kernel spec allows for a very limited subset of features from "
                f"the Python language. In particular, the usage of {type(node)} in the resulting "
                "ast is forbidden. The expression that caused this error was "
                f"{astunparse.unparse(node)}."
            )

    kernel = eval_(tree)
    if not isinstance(kernel, pm.gp.cov.Covariance):
        raise TypeError(
            "The kernel spec must produce a PyMC Covariance instance. Got {type(kernel)} instead."
        )
    return kernel


def make_hierarchical_gps_eigenfunctions(
    hierarchy: NestedHierarchy,
    time: np.ndarray,
    name_prefix: str = "",
    level_kwargs: Optional[Dict[int, Dict[str, Any]]] = None,
) -> Dict[int, Tuple[np.ndarray, str]]:
    model = pm.modelcontext(None)
    if len(name_prefix) and not name_prefix.endswith("_"):
        name_prefix = name_prefix + "_"

    if level_kwargs is None:
        level_kwargs = {}
    else:
        if not all(isinstance(key, int) for key in level_kwargs.keys()):
            raise TypeError(
                f"All keys of level_kwargs must be integers: {level_kwargs}"
            )
    eigenfunctions_at_depth = {}

    for depth in range(hierarchy.depth):
        level_conf = level_kwargs.get(depth, {}).copy()
        kernel = make_covariance_kernel(level_conf.pop("kernel", "ExpQuad(1, 1)"))
        if depth > 0:
            level_conf.setdefault("zerosum", True)
        eigfun = make_centered_gp_eigendecomp(time, kernel=kernel, **level_conf)
        if depth == 0:
            coord_name = f"{name_prefix}basis"
        else:
            level = hierarchy.depth_to_level[
                depth + 1
            ]  # The GP targets the next level of the hierarchy
            coord_name = f"{name_prefix}{level}_basis"
        assert coord_name not in model.coords, f"Repeated coordinate: {coord_name}"
        model.add_coords({coord_name: pd.RangeIndex(eigfun.shape[-1])})
        eigenfunctions_at_depth[depth] = (eigfun, coord_name)
    return eigenfunctions_at_depth


class WithinBlockGP(ModelBlock):
    """Unobserved variables for a within block Gaussian Process

    This block adds a Gaussian Process within a block.

    The config dictionary for this block accepts the following parameters

        nested_hierarchies: sequence of str, optional
            It defines the hierarchy structure for the unobserved variables. It should
            be compatible with that defined in `SortNestedHierarchies` block, meaning it
            can be equal to it or a subset, but should not specify a different hierarchy
            direction. If not specified, a single variable is added.
        name_prefix: str, defaults to "gp"
            Prefix for the unobserved variables.
        parametrization: str, dict[int, str] or dict[str, str], defaluts to "non-centerd"
            Specifies the hierarchical parametrization of the variables. It can be one
            of `non-centered` or `zero-sum`. If a single string is passed, that
            parametrization is used for all levels of the hierarchy.
        parametrized_by_level: bool, defaults to False
            Whether the parametrization dict applies per-level depth (integer keys) or
            per-dim (string keys).
        coef_dims: sequence of str, optional
            Dimension names for the observed features. One Gaussian Process will be
            created for each coordinate in each specified dimension, for each level of
            the hierarchy. If coords={"feature": ("A", "B")} and coef_dims = ["feature"],
            two gaussian processes will be added in each level. If not specified, a
            single process will be created per level. Similarly, this determines the
            number of scale variables created for each level of the hierarchy.
        time_column: str
            Name of the data column which holds the time predictor for the block.
        level_scale_kwargs: dict[int, dict[str, Any]], optional
            Configuration of the scale variables in each level. It can be used to
            specify whether a given scale is fixed at a certain value or learnable,
            in which case the following types of pooling are allowed:
            ["pooled", "partial", "none"]. The prior distribution of learnable scales
            can be specified via the "distribution" and "prior_kwargs" keys. By default,
            scales for the first level as well as intermediate levels with less than
            three groups are not learnable and fixed at 1. The remaining scales are
            given a pooled unit HalfNormal prior by default. See the documentation of
            nested_hierarchy_rvs.make_hierarchical_weights for more details.
        level_kernel_kwargs: dict[int, dict[str, Any]], optional
            Configuration for the Gaussian Process in each level. It can be used to
            define the kernel used via the "kernel" key, and whether a zero-sum
            parametrization is wanted via the "zerosum" key. Additionally, the
            "variance_limit" key controls the number of eigen vectors created. The
            smaller this number, the fewer vectors (and consequently variables) are
            created. By default, an "ExpQuad(1, 1)" kernel is used in each level, with
            "zerosum", except for the 0th level, where "zerosum" is set to False. The
            default  "variance_limit" is 0.95. See the documentation of
             blocks.gp.make_hierarchical_gps_eigenfunctions for more details.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "gp": {
                "nested_hierarchies": ["group", "cage", "ids"],
                "name_prefix": "gp",
                "parametrization": {
                    1: "centered",
                    2. "zero-sum",
                    3. "non-centered",
                }",
                "parametrized_by_level": True,
                "coef_dims": ["feature"],
                "time_column: "bins",
                "level_scale_kwargs": {
                    1: {
                     "learnable": False,
                     "value": 1,
                    },
                    2: {
                        "learnable": True,
                        "pooling": "complete
                    },
                },
                "level_kernel_kwargs": {
                    0: {
                        "zero-sum": False,
                    },
                    1: {
                        "kernel": "ExpQuad(1, 1) + Periodic(1, 1, 1)",
                        "zero-sum": True,
                    },
                    3: {
                        "kernel": "(ExpQuad(1, 1) + Periodic(1, 1, 1) ** 2) * Matern32(1, ls=10)"
                        "variance_limit": 0.5,
                        "zero-sum": True,
                    },
                },
            },
            ...
        }

        blocks_config = {
            ...
            "gp": WithinBlockGP,
            ...
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    default_config_key = "within_block_gp"

    @classmethod
    def make_root_gp(
        cls,
        level: DimName,
        hierarchy: NestedHierarchy,
        name_prefix: str,
        coef_dims: Tuple[str, ...],
        level_eigenfunctions: Dict[int, Tuple[np.ndarray, DimName]],
        rvs_in_level: RvsInLevelType,
        **kwargs,
    ) -> TensorVariable:
        gp_basis, basis_dim = level_eigenfunctions[0]
        coefs = pm.Normal(
            f"{name_prefix}coefs_baseline", 0, 1, dims=coef_dims + (basis_dim,)
        )
        target_level = hierarchy.depth_to_level[hierarchy.level_depth[level] + 1]
        if target_level not in rvs_in_level:
            rvs_in_level[target_level] = []
        rvs_in_level[target_level].append((ROOT_LEVEL, coefs))
        return pm.Deterministic(
            f"{name_prefix}baseline",
            pt.tensordot(gp_basis, coefs, axes=[[1], [coefs.ndim - 1]]),
            dims=("time_bin",) + coef_dims,
        )

    @classmethod
    def make_intermediate_gp(
        cls,
        parent: TensorVariable,
        depth: int,
        ind: int,
        level: DimName,
        hierarchy: NestedHierarchy,
        dim_name: str,
        model: Model,
        parametrization: ParametrizationType,
        parametrized_by_level: bool,
        scales: ScalesMapping,
        name_prefix: str,
        coef_dims: Tuple[str, ...],
        level_eigenfunctions: Dict[int, Tuple[np.ndarray, str]],
        rvs_in_level: RvsInLevelType,
        **kwargs,
    ):
        gp_basis, basis_dim = level_eigenfunctions[depth]
        if depth > 1:
            parent = parent[..., ind]
        target_level = hierarchy.depth_to_level[hierarchy.level_depth[level] + 1]
        if target_level not in rvs_in_level:
            rvs_in_level[target_level] = []

        # We can't use a CenteredNormal if dim_name size is 1
        (shape,) = model.shape_from_dims((dim_name,))
        if isinstance(parametrization, dict):
            if parametrized_by_level:
                param = parametrization[depth]  # type: ignore
            else:
                param = parametrization[dim_name]  # type: ignore
        elif parametrization is None:
            param = "non-centered"
        else:
            param = parametrization

        if param == "zero-sum" and shape < 2:
            raise ValueError(
                f"zero-sum parametrization cannot be used for dim_name {dim_name} "
                f"because it's shape {shape} is <2"
            )

        sd = scales[dim_name]
        if level not in rvs_in_level:
            rvs_in_level[level] = []
        if param == "non-centered":
            coefs = pm.Normal(
                f"{name_prefix}coefs_{dim_name}",
                mu=0,
                sigma=1,
                dims=coef_dims + (dim_name, basis_dim),
            )
            rvs_in_level[target_level].append((dim_name, coefs))
        elif param == "zero-sum":
            coefs = CenteredNormal(
                f"{name_prefix}coefs_{dim_name}",
                sigma=1,
                axis=-2,
                dims=coef_dims + (dim_name, basis_dim),
            )
            rvs_in_level[target_level].append(
                (dim_name, model[coefs.name + "_truncated_"])
            )
        else:
            raise ValueError(
                f"GPs only allow 'non-centered' and 'zero-sum' parametrizations, "
                f"found {param} instead."
            )
        gp_offset = pm.Deterministic(
            f"{name_prefix}{dim_name}_offset",
            pt.tensordot(
                gp_basis,
                sd[..., None, None] * coefs,
                axes=[[1], [coefs.ndim - 1]],
            ),
            dims=("time_bin",) + coef_dims + (dim_name,),
        )
        return pm.Deterministic(
            f"{name_prefix}{dim_name}",
            parent[..., None] + gp_offset,
            dims=("time_bin",) + coef_dims + (dim_name,),
        )

    @classmethod
    def make_leaf_gp(
        cls, parent: TensorVariable, ind: int, depth: int, subtree: Indexes, **kwargs
    ) -> Tuple[TensorVariable, Indexes]:
        if depth > 1:
            parent = parent[..., ind]
        return (parent, subtree)

    @classmethod
    def make_hierarchical_gps(
        cls,
        hierarchy: NestedHierarchy,
        time: np.ndarray,
        name_prefix: str,
        coef_dims: Optional[Sequence[str]] = None,
        parametrization: ParametrizationType = None,
        parametrized_by_level: bool = False,
        level_kernel_kwargs: Optional[Dict[int, Dict[str, Any]]] = None,
        level_scale_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[TensorVariable, Indexes], RvsInLevelType, RvsInLevelType]:
        model = pm.modelcontext(None)
        name_prefix = (
            name_prefix + "_"
            if len(name_prefix) > 0 and not name_prefix.endswith("_")
            else name_prefix
        )
        coef_dims = dims_to_tuple(coef_dims)
        level_eigenfunctions = make_hierarchical_gps_eigenfunctions(
            hierarchy=hierarchy,
            time=time,
            name_prefix=name_prefix,
            level_kwargs=level_kernel_kwargs,
        )
        scales, scales_in_level = make_hierarchical_weights(
            hierarchy=hierarchy,
            name_prefix=name_prefix,
            coef_dims=coef_dims,
            level_kwargs=level_scale_kwargs,
        )
        gps_in_level: RvsInLevelType = {}
        root_kwargs = dict(
            name_prefix=name_prefix,
            coef_dims=coef_dims,
            level_eigenfunctions=level_eigenfunctions,
            rvs_in_level=gps_in_level,
        )

        if isinstance(parametrization, dict):
            correct_type = int if parametrized_by_level else str
            if not all(isinstance(key, correct_type) for key in parametrization.keys()):
                raise TypeError(
                    f"All keys of parametrization must be of type {correct_type}: {parametrization}"
                )

        intermediate_kwargs = dict(
            model=model,
            parametrization=parametrization,
            parametrized_by_level=parametrized_by_level,
            scales=scales,
            name_prefix=name_prefix,
            coef_dims=coef_dims,
            level_eigenfunctions=level_eigenfunctions,
            rvs_in_level=gps_in_level,
        )
        return (
            dict(
                hierarchy.walk_hierarchy(
                    root_callback=cls.make_root_gp,
                    root_kwargs=root_kwargs,
                    intermediate_callback=cls.make_intermediate_gp,
                    intermediate_kwargs=intermediate_kwargs,
                    leaf_callback=cls.make_leaf_gp,
                    leaf_kwargs=None,
                )
            ),
            gps_in_level,
            scales_in_level,
        )

    def make_within_block_component(
        self,
        data: DataFrame,
        nested_hierarchies: Optional[Sequence[str]] = None,
        name_prefix: str = "gp",
        level_scale_kwargs: Optional[Dict[str, Any]] = None,
        level_kernel_kwargs: Optional[Dict[int, Dict[str, Any]]] = None,
        parametrization: ParametrizationType = None,
        parametrized_by_level: bool = False,
        *,
        coef_dims: Optional[Sequence[str]] = None,
        time_column: Optional[str] = None,
        model: Optional[Model] = None,
        **kwargs,
    ) -> TensorVariable:
        if time_column is None:
            warnings.warn(
                "GP blocks now require an explicit time_column to be specified in the "
                "config dictionary. Not specifying it will raise an error in the future."
                '\n\tDefaulting to "bins"',
                FutureWarning,
            )
            time_column = "bins"
        self.name_prefix = name_prefix
        self.time_column = time_column
        self.coef_dims = coef_dims
        bins_idx, time_bin = (
            np.asarray(_) for _ in data[time_column].factorize(sort=True)
        )

        model = pm.modelcontext(model=model)
        hierarchy = self.hierarchy = NestedHierarchy(
            data, nested_hierarchies=nested_hierarchies
        )

        if "time_bin" not in model.coords:
            model.add_coords({"time_bin": time_bin})
        for dim, coords in hierarchy.coords.items():
            if dim not in model.coords:
                model.add_coords({dim: coords})

        gp_inds, gps_in_level, scales_in_level = self.make_hierarchical_gps(
            hierarchy,
            time=time_bin,
            name_prefix=name_prefix,
            level_kernel_kwargs=level_kernel_kwargs,
            level_scale_kwargs=level_scale_kwargs,
            coef_dims=coef_dims,
            parametrization=parametrization,
            parametrized_by_level=parametrized_by_level,
            **kwargs,
        )
        if coef_dims is None:
            log_mu = pt.zeros((len(model.coords["observation"]),))
        else:
            ds = coef_dims if not isinstance(coef_dims, str) else [coef_dims]
            log_mu = pt.zeros(
                tuple(
                    [len(model.coords["observation"])]
                    + [len(model.coords[d]) for d in ds]
                )
            )
        for gp, inds in gp_inds.items():
            if isinstance(inds, Index):
                inds = inds.values
            log_mu = pt.set_subtensor(log_mu[inds], gp[bins_idx[inds]])
        self.level_random_effects = {  # type: ignore
            "gp": gps_in_level,
            "weight": scales_in_level,
        }
        return log_mu

    def make_latent_rvs(
        self,
        *,
        data: Optional[DataFrame] = None,
        config: Optional[Dict[str, Any]] = None,
    ) -> TensorVariable:
        conf = self.read_config(config)
        return self.make_within_block_component(data, **conf)

    def _gp_snr(self, gp: xr.DataArray) -> xr.DataArray:
        return np.abs(gp) / gp.std(dim=["chain", "draw"])

    def calculate_relative_snr(
        self,
        idata: xr.DataTree,
        name_prefix: Optional[str] = None,
        main_effect: Optional[Any] = None,
        reference: Optional[Any] = None,
        observed_feature_dim: Optional[str] = None,
        normalized: bool = False,
        time_axis: str = "time_bin",
    ) -> xr.DataArray:
        hierarchy = self.hierarchy
        name_prefix = name_prefix or self.name_prefix
        if observed_feature_dim is None:
            observed_feature_dim = (
                self.coef_dims  # type: ignore
                if not isinstance(self.coef_dims, (list, tuple))
                else self.coef_dims[-1]
            )

        name_prefix = name_prefix if name_prefix.endswith("_") else name_prefix + "_"

        if main_effect is None:
            main_effect = hierarchy.nested_hierarchies[0]
        if main_effect not in hierarchy.coords:
            raise ValueError(
                f"Unknown main effect {main_effect:!r}. "
                f"Known values are {list(hierarchy.coords)}"
            )
        gp_name = f"{name_prefix}{main_effect}"
        reference = reference or hierarchy.coords[main_effect][0]
        not_reference = idata.posterior.coords[main_effect] != reference  # type: ignore

        if normalized:
            baseline = idata.posterior[f"{name_prefix}baseline"]  # type: ignore
            baseline_SNR = self._gp_snr(baseline).mean(dim=time_axis)
        else:
            baseline_SNR = 1
        gp = idata.posterior[gp_name]  # type: ignore
        diff = gp.sel({main_effect: not_reference}) - gp.sel({main_effect: reference})
        SNR = self._gp_snr(diff) / baseline_SNR
        diff_var = diff.var(dim=["chain", "draw"])
        if observed_feature_dim is None:
            return SNR.mean(dim=[time_axis])
        else:
            var_ratio = diff_var / diff_var.sum(dim=observed_feature_dim)
            y = var_ratio * SNR
            return xr.concat(
                [
                    SNR.mean(dim=[time_axis]),
                    y.mean(dim=[observed_feature_dim, time_axis]).expand_dims(
                        {observed_feature_dim: ["combined"]}
                    ),
                ],
                dim=observed_feature_dim,
            )

    def calculate_signal_to_noise_ratio(
        self,
        idata: xr.DataTree,
        name_prefix: Optional[str] = None,
        main_effect: Optional[Any] = None,
        reference: Optional[Any] = None,
        normalized: bool = False,
        time_axis: str = "time_bin",
    ) -> xr.DataArray:
        name_prefix = name_prefix or self.name_prefix
        name_prefix = name_prefix if name_prefix.endswith("_") else name_prefix + "_"

        hierarchy = self.hierarchy
        if main_effect is None:
            main_effect = hierarchy.nested_hierarchies[0]
        if main_effect not in hierarchy.coords:
            raise ValueError(
                f"Unknown main effect {main_effect:!r}. "
                f"Known values are {list(hierarchy.coords)}"
            )
        reference = reference or hierarchy.coords[main_effect][0]
        gp_name = f"{name_prefix}{main_effect}"
        not_reference = idata.posterior.coords[main_effect] != reference  # type: ignore
        gp = idata.posterior[gp_name]  # type: ignore
        diff = gp.sel({main_effect: not_reference}) - gp.sel({main_effect: reference})
        unnormed_SNR = self._gp_snr(diff).mean(dim=time_axis)
        if normalized:
            baseline = idata.posterior[f"{name_prefix}baseline"]  # type: ignore
            baseline_SNR = self._gp_snr(baseline).mean(dim=time_axis)
            SNR = unnormed_SNR / baseline_SNR
        else:
            SNR = unnormed_SNR
        return SNR

    def summary_weights(
        self,
        idata: xr.DataTree,
        name_prefix: Optional[str] = None,
        kind: Literal["all", "stats", "diagnostics"] = "stats",
        **kwargs,
    ):
        name_prefix = name_prefix or self.name_prefix
        data_vars = [n for n in idata.posterior if n.startswith(name_prefix)]  # type: ignore
        coefs = [
            n
            for n in data_vars
            if "coefs" in n
            and not (n.endswith("raw") or n.endswith("truncated_"))
            and "weight" not in n
        ]
        weights = [n for n in data_vars if n not in coefs and "weight" in n]
        if len(weights) > 0:
            return az.summary(idata, var_names=weights, kind=kind)

    def summary_relative_snr(
        self,
        idata: xr.DataTree,
        name_prefix: Optional[str] = None,
        main_effect: Optional[Any] = None,
        reference: Optional[Any] = None,
        observed_feature_dim: Optional[str] = None,
        time_axis: str = "time_bin",
        normalized: bool = False,
        fmt: Literal["wide", "long", "xarray"] = "xarray",
        **kwargs,
    ):
        relative_snr = self.calculate_relative_snr(
            idata,
            name_prefix=name_prefix,
            main_effect=main_effect,
            reference=reference,
            observed_feature_dim=observed_feature_dim,
            time_axis=time_axis,
            normalized=normalized,
        )
        return az.summary(
            relative_snr, kind="stats", coords=relative_snr.coords, fmt=fmt
        )

    def summary_signal_to_noise_ratio(
        self,
        idata: xr.DataTree,
        name_prefix=None,
        main_effect=None,
        reference=None,
        time_axis="time_bin",
        normalized=False,
        fmt="xarray",
        **kwargs,
    ):
        snr = self.calculate_signal_to_noise_ratio(
            idata,
            name_prefix=name_prefix,
            main_effect=main_effect,
            reference=reference,
            normalized=normalized,
            time_axis=time_axis,
        )
        return az.summary(snr, kind="stats", coords=snr.coords, fmt=fmt)

    @staticmethod
    def _plot_marginal_dist(data, *, ax, color, label):
        """Plot the KDE of the flattened samples on a matplotlib axis.

        Replacement for the matplotlib-axis based ``arviz.plot_dist`` that was
        removed in ArviZ 1.x.
        """
        flat = xr.DataArray(np.ravel(np.asarray(data)), dims=["sample"])
        kde = flat.azstats.kde(dim="sample")
        ax.plot(
            kde.sel(plot_axis="x").values,
            kde.sel(plot_axis="y").values,
            color=color,
            label=label,
        )

    def plot_weights(
        self,
        idata: xr.DataTree,
        name_prefix=None,
        **kwargs,
    ):
        name_prefix = name_prefix or self.name_prefix
        data_vars = [n for n in idata.posterior if n.startswith(name_prefix)]  # type: ignore
        coefs = [
            n
            for n in data_vars
            if "coefs" in n
            and not (n.endswith("raw") or n.endswith("truncated_"))
            and "weight" not in n
        ]
        weights = [n for n in data_vars if n not in coefs and "weight" in n]
        if len(weights) > 0:
            return _plot_dist_all(idata, weights)

    def plot_relative_snr(
        self,
        idata: xr.DataTree,
        name_prefix=None,
        main_effect=None,
        reference=None,
        observed_feature_dim="feature",
        time_axis="time_bin",
        normalized=False,
        ax=None,
        **kwargs,
    ):
        relative_snr = self.calculate_relative_snr(
            idata,
            name_prefix=name_prefix,
            main_effect=main_effect,
            reference=reference,
            observed_feature_dim=observed_feature_dim,
            time_axis=time_axis,
            normalized=normalized,
        )
        if ax is None:
            _, ax = plt.subplots(1, 1)
        if observed_feature_dim is None:
            observed_feature_dim = (
                self.coef_dims
                if not isinstance(self.coef_dims, (list, tuple))
                else self.coef_dims[-1]
            )
        if observed_feature_dim is None:
            self._plot_marginal_dist(
                relative_snr,
                color="C0",
                ax=ax,
                label="Relative SNR",
            )
        else:
            features = relative_snr.coords[observed_feature_dim]
            for i, feature in enumerate(features):
                self._plot_marginal_dist(
                    relative_snr.sel({observed_feature_dim: feature}),
                    color=f"C{i}",
                    ax=ax,
                    label=f"{feature.data} Relative SNR",
                )
        return ax

    def plot_signal_to_noise_ratio(
        self,
        idata: xr.DataTree,
        name_prefix=None,
        main_effect=None,
        reference=None,
        observed_feature_dim=None,
        time_axis="time_bin",
        normalized=False,
        ax=None,
        **kwargs,
    ):
        snr = self.calculate_signal_to_noise_ratio(
            idata,
            name_prefix=name_prefix,
            main_effect=main_effect,
            reference=reference,
            normalized=normalized,
            time_axis=time_axis,
        )
        if ax is None:
            _, ax = plt.subplots(1, 1)
        if observed_feature_dim is None:
            observed_feature_dim = (
                self.coef_dims
                if not isinstance(self.coef_dims, (list, tuple))
                else self.coef_dims[-1]
            )
        if observed_feature_dim is None:
            self._plot_marginal_dist(
                snr,
                color="C0",
                ax=ax,
                label="SNR",
            )
        else:
            features = snr.coords[observed_feature_dim]
            for i, feature in enumerate(features):
                self._plot_marginal_dist(
                    snr.sel({observed_feature_dim: feature}),
                    color=f"C{i}",
                    ax=ax,
                    label=f"{feature.data} SNR",
                )
        return ax

    @classmethod
    def _plot_gp_effect(
        cls, idata: xr.DataTree, effect_name: str, time_dim: str = "time_bin"
    ):
        effect_data = idata.posterior[effect_name]  # type: ignore
        hdi_99 = az.hdi(effect_data, prob=0.99)
        hdi_50 = az.hdi(effect_data, prob=0.50)
        mean = effect_data.mean(dim=["chain", "draw"])
        x = effect_data.coords.get(time_dim)
        extra_dims = [d for d in mean.dims if d not in ["chain", "draw", time_dim]]
        extra_coords = [mean.coords[d] for d in extra_dims]
        nrows = int(np.prod([len(v) for v in extra_coords]))
        fig, axs = plt.subplots(
            nrows, 1, figsize=(8, 4 + (nrows - 1)), sharex=True, sharey=True
        )
        if not isinstance(axs, np.ndarray):
            axs = np.array([axs])
        ax = None
        for coord_val, ax in zip(itertools.product(*extra_coords), axs):
            selector = dict(zip(extra_dims, coord_val))
            m = mean.sel(selector).values
            low_hdi_50 = hdi_50.sel(**selector, ci_bound="lower").values.flatten()
            high_hdi_50 = hdi_50.sel(**selector, ci_bound="upper").values.flatten()
            low_hdi_99 = hdi_99.sel(**selector, ci_bound="lower").values.flatten()
            high_hdi_99 = hdi_99.sel(**selector, ci_bound="upper").values.flatten()
            ax.fill_between(x, low_hdi_99, high_hdi_99, color="C0", alpha=0.3)
            ax.fill_between(x, low_hdi_50, high_hdi_50, color="C0", alpha=0.3)
            ax.plot(x, m, color="C0")
            ax.axhline(color="k", linestyle="--")
            title = (
                effect_name
                + " "
                + "_".join(
                    [f"{d}={c.values.flatten()[0]}" for d, c in selector.items()]
                )
            )
            ax.set_title(title)
        if ax is not None:
            ax.set_xlabel("Time in block")
        handles = [
            plt.Line2D([], [], color="C0"),
            plt.matplotlib.patches.Patch(color="C0", alpha=0.6),
            plt.matplotlib.patches.Patch(color="C0", alpha=0.3),
        ]
        labels = ["Mean effect", "50% HDI", "99% HDI"]
        ax = axs[len(axs) // 2]
        ax.legend(handles, labels, bbox_to_anchor=(1, 1), loc="upper left")
        return fig, axs

    def plot_gp(
        self,
        idata: xr.DataTree,
        name_prefix: Optional[str] = "gp",
        time_dim: str = "time_bin",
        **kwargs,
    ):
        name_prefix = name_prefix or self.name_prefix
        data_vars = [n for n in idata.posterior if n.startswith(name_prefix)]  # type: ignore
        baseline = f"{name_prefix}_baseline"
        gp_offsets = [n for n in data_vars if n.endswith("_offset")]
        plots = []
        for effect_name in [baseline] + gp_offsets:
            plots.append(self._plot_gp_effect(idata, effect_name, time_dim=time_dim))
        return plots


class WithinBlockCorrelatedGPBase(WithinBlockGP):
    default_config_key = "within_block_correlated_gp"

    @classmethod
    def make_root_gp(  # type: ignore
        cls,
        level: DimName,
        hierarchy: NestedHierarchy,
        name_prefix: str,
        coef_dims: Tuple[str, ...],
        level_eigenfunctions: Dict[int, Tuple[np.ndarray, DimName]],
        correlator: TensorVariable,
        rvs_in_level: RvsInLevelType,
        **kwargs,
    ) -> TensorVariable:
        target_level = hierarchy.depth_to_level[hierarchy.level_depth[level] + 1]
        if target_level not in rvs_in_level:
            rvs_in_level[target_level] = []
        gp_basis, basis_dim = level_eigenfunctions[0]
        coefs = pm.Normal(
            f"{name_prefix}coefs_baseline", 0, 1, dims=coef_dims + (basis_dim,)
        )
        rvs_in_level[target_level].append((ROOT_LEVEL, coefs))
        # To correlate the coefficients we need to do two steps.
        # 1) A matrix product between R and the observed features dim
        # 2) Transpose the results so that the first dim of R goes where the
        # observed features dim was originally
        corr_coefs = pt.tensordot(
            correlator, coefs, axes=[[1], [coefs.ndim - 2]]
        ).dimshuffle((*range(1, coefs.ndim - 1), 0, coefs.ndim - 1))
        return pm.Deterministic(
            f"{name_prefix}baseline",
            pt.tensordot(gp_basis, corr_coefs, axes=[[1], [coefs.ndim - 1]]),
            dims=("time_bin",) + coef_dims,
        )

    @classmethod
    def make_intermediate_gp(  # type: ignore
        cls,
        parent: TensorVariable,
        depth: int,
        ind: int,
        level: DimName,
        hierarchy: NestedHierarchy,
        dim_name: str,
        model: Model,
        parametrization: ParametrizationType,
        parametrized_by_level: bool,
        scales: ScalesMapping,
        name_prefix: str,
        coef_dims: Tuple[str, ...],
        level_eigenfunctions: Dict[int, Tuple[np.ndarray, str]],
        correlator: TensorVariable,
        rvs_in_level: RvsInLevelType,
        **kwargs,
    ) -> TensorVariable:
        gp_basis, basis_dim = level_eigenfunctions[depth]
        if depth > 1:
            parent = parent[..., ind]
        target_level = hierarchy.depth_to_level[hierarchy.level_depth[level] + 1]
        if target_level not in rvs_in_level:
            rvs_in_level[target_level] = []
        # We can't use a CenteredNormal if dim size is 1
        (shape,) = model.shape_from_dims((dim_name,))
        if isinstance(parametrization, dict):
            if parametrized_by_level:
                param = parametrization.get(depth, "non-centered")  # type: ignore
            else:
                param = parametrization.get(dim_name, "non-centered")  # type: ignore
        elif parametrization is None:
            param = "non-centered"
        else:
            param = parametrization

        if param == "zero-sum" and shape < 2:
            raise ValueError(
                f"zero-sum parametrization cannot be used for dim_name {dim_name} "
                f"because it's shape {shape} is <2"
            )

        sd = scales[dim_name]
        if level not in rvs_in_level:
            rvs_in_level[level] = []
        if param == "non-centered":
            coefs = pm.Normal(
                f"{name_prefix}coefs_{dim_name}",
                mu=0,
                sigma=1,
                dims=coef_dims + (dim_name, basis_dim),
            )
            rvs_in_level[target_level].append((dim_name, coefs))
        elif param == "zero-sum":
            coefs = CenteredNormal(
                f"{name_prefix}coefs_{dim_name}",
                sigma=1,
                axis=-2,
                dims=coef_dims + (dim_name, basis_dim),
            )
            rvs_in_level[target_level].append(
                (dim_name, model[coefs.name + "_truncated_"])
            )
        else:
            raise ValueError(
                f"GPs only allow 'non-centered' and 'zero-sum' parametrizations, "
                f"found {param} instead."
            )
        # To correlate the coefficients we need to do two steps.
        # 1) A matrix product between R and the observed features dim
        # 2) Transpose the results so that the first dim of R goes where the
        # observed features dim was originally
        corr_coefs = pt.tensordot(
            correlator, coefs, axes=[[1], [coefs.ndim - 3]]
        ).dimshuffle((*range(1, coefs.ndim - 2), 0, coefs.ndim - 2, coefs.ndim - 1))
        gp_offset = pm.Deterministic(
            f"{name_prefix}{dim_name}_offset",
            pt.tensordot(
                gp_basis,
                sd[..., None, None] * corr_coefs,
                axes=[[1], [coefs.ndim - 1]],
            ),
            dims=("time_bin",) + coef_dims + (dim_name,),
        )
        return pm.Deterministic(
            f"{name_prefix}{dim_name}",
            parent[..., None] + gp_offset,
            dims=("time_bin",) + coef_dims + (dim_name,),
        )

    @classmethod
    def make_hierarchical_gps(  # type: ignore
        cls,
        hierarchy: NestedHierarchy,
        time: np.ndarray,
        name_prefix: str,
        coef_dims: Optional[Sequence[str]] = None,
        level_kernel_kwargs: Optional[Dict[int, Dict[str, Any]]] = None,
        level_scale_kwargs: Optional[Dict[str, Any]] = None,
        parametrization: ParametrizationType = None,
        parametrized_by_level: bool = False,
        correlator_kwargs: Optional[Dict[str, Any]] = None,
    ):
        name_prefix = (
            name_prefix + "_"
            if len(name_prefix) > 0 and not name_prefix.endswith("_")
            else name_prefix
        )
        coef_dims = dims_to_tuple(coef_dims)
        model = pm.modelcontext(None)
        if not coef_dims or len(model.coords[coef_dims[-1]]) == 1:
            raise ValueError(
                "Cannot add correlations across GPs with only a single observed feature. "
                f"While creating hierarchical_gps, the coef_dims = {coef_dims}, which implies "
                f"{model.coords[coef_dims[-1]]} as the observed feature coordinates."
            )
        level_eigenfunctions = make_hierarchical_gps_eigenfunctions(
            hierarchy=hierarchy,
            time=time,
            name_prefix=name_prefix,
            level_kwargs=level_kernel_kwargs,
        )
        scales, scales_in_level = make_hierarchical_weights(
            hierarchy=hierarchy,
            name_prefix=name_prefix,
            coef_dims=coef_dims,
            level_kwargs=level_scale_kwargs,
        )

        if correlator_kwargs is None:
            correlator_kwargs = {}
        correlator = cls.build_correlator_matrix(
            coef_dims[-1],
            name_prefix=name_prefix,
            **correlator_kwargs,
        )

        gps_in_level: RvsInLevelType = {}
        root_kwargs = dict(
            name_prefix=name_prefix,
            coef_dims=coef_dims,
            level_eigenfunctions=level_eigenfunctions,
            correlator=correlator,
            rvs_in_level=gps_in_level,
        )

        if isinstance(parametrization, dict):
            correct_type = int if parametrized_by_level else str
            if not all(isinstance(key, correct_type) for key in parametrization.keys()):
                raise TypeError(
                    f"All keys of parametrization must be of type {correct_type}: {parametrization}"
                )

        intermediate_kwargs = dict(
            model=model,
            parametrization=parametrization,
            parametrized_by_level=parametrized_by_level,
            scales=scales,
            name_prefix=name_prefix,
            coef_dims=coef_dims,
            level_eigenfunctions=level_eigenfunctions,
            correlator=correlator,
            rvs_in_level=gps_in_level,
        )
        return (
            dict(
                hierarchy.walk_hierarchy(
                    root_callback=cls.make_root_gp,
                    root_kwargs=root_kwargs,
                    intermediate_callback=cls.make_intermediate_gp,
                    intermediate_kwargs=intermediate_kwargs,
                    leaf_callback=cls.make_leaf_gp,
                    leaf_kwargs=None,
                )
            ),
            gps_in_level,
            scales_in_level,
        )

    @classmethod
    def build_correlator_matrix(
        cls, dim: DimName, name_prefix: str = "", **kwargs
    ) -> TensorVariable:
        raise NotImplementedError


class WithinBlockCorrelatedGP(WithinBlockCorrelatedGPBase):
    """Unobserved variables for within block correlated Gaussian Processes

    This block adds Gaussian Process within a block which are correlated across
    observed features. The correlation prior uses a HyperbalUniform distribution.

    The config dictionary for this block accepts the following parameters

        nested_hierarchies: sequence of str, optional
            It defines the hierarchy structure for the unobserved variables. It should
            be compatible with that defined in `SortNestedHierarchies` block, meaning it
            can be equal to it or a subset, but should not specify a different hierarchy
            direction. If not specified, a single variable is added.
        name_prefix: str, defaults to "gp"
            Prefix for the unobserved variables.
        parametrization: str, dict[int, str] or dict[str, str], defaluts to "non-centerd"
            Specifies the hierarchical parametrization of the variables. It can be one
            of `non-centered` or `zero-sum`. If a single string is passed, that
            parametrization is used for all levels of the hierarchy.
        parametrized_by_level: bool, defaults to False
            Whether the parametrization dict applies per-level depth (integer keys) or
            per-dim (string keys).
        coef_dims: sequence of str
            Dimension names for the observed features. One correlated Gaussian Process
            will be created for each coordinate in each specified dimension, for each
            level of the hierarchy. If coords={"feature": ("A", "B")} and
            coef_dims = ["feature"], two processes will be added in each level.
            Similarly, this determines the number of scale variables created for each
            level of the hierarchy.
        time_column: str
            Name of the data column which holds the time predictor for the block.
        level_scale_kwargs: dict[int, dict[str, Any]], optional
            Configuration of the scale variables in each level. It can be used to
            specify whether a given scale is fixed at a certain value or learnable,
            in which case the following types of pooling are allowed:
            ["pooled", "partial", "none"]. The prior distribution of learnable scales
            can be specified via the "distribution" and "prior_kwargs" keys. By default,
            scales for the first level as well as intermediate levels with less than
            three groups are not learnable and fixed at 1. The remaining scales are
            given a pooled unit HalfNormal prior by default. See the documentation of
            nested_hierarchy_rvs.make_hierarchical_weights for more details.
    parametrization of the variables.
        level_kernel_kwargs: dict[int, dict[str, Any]], optional
            Configuration for the Gaussian Process in each level. It can be used to
            define the kernel used via the "kernel" key, and whether a zero-sum
            parametrization is wanted via the "zerosum" key. Additionally, the
            "variance_limit" key controls the number of eigen vectors created. The
            smaller this number, the fewer vectors (and consequently variables) are
            created. By default, an "ExpQuad(1, 1)" kernel is used in each level, with
            "zerosum", except for the 0th level, where "zerosum" is set to False. The
            default  "variance_limit" is 0.95. See the documentation of
             blocks.gp.make_hierarchical_gps_eigenfunctions for more details.
        correlator_kwargs: dict, defaults to {"alpha": 1.0}
            The alpha argument determines the prior concentration for the correlator
            matrix. See blocks.distributions.HyperBallUniform for more details.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "gp": {
                "nested_hierarchies": ["group", "cage", "ids"],
                "name_prefix": "gp",
                "parametrization": {
                    1: "centered",
                    2. "zero-sum",
                    3. "non-centered",
                }",
                "parametrized_by_level": True,
                "coef_dims": ["feature"],
                "time_column: "bins",
                "level_scale_kwargs": {
                    1: {
                     "learnable": False,
                     "value": 1,
                    },
                    2: {
                        "learnable": True,
                        "pooling": "complete
                    },
                },
                "level_kernel_kwargs": {
                    0: {
                        "zero-sum": False,
                    },
                    1: {
                        "kernel": "ExpQuad(1, 1) + Periodic(1, 1, 1)",
                        "zero-sum": True,
                    },
                    3: {
                        "kernel": "(ExpQuad(1, 1) + Periodic(1, 1, 1) ** 2) * Matern32(1, ls=10)"
                        "variance_limit": 0.5,
                        "zero-sum": True,
                    },
                },
                "correlator_kwargs": {"alpha": 2.0},
            },
            ...
        }

        blocks_config = {
            ...
            "gp": WithinBlockCorrelatedGP,
            ...
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    @classmethod
    def build_correlator_matrix(
        cls, dim: DimName, name_prefix: str = "", alpha=1.0
    ) -> TensorVariable:  # type: ignore
        model = pm.modelcontext(None)

        correl_dim = f"{dim}_correlator_"
        N_correl = len(model.coords[dim])
        if correl_dim not in model.coords:
            model.add_coords({correl_dim: list(range(N_correl - 1)) + ["ignored"]})

        r = HyperballUniform(
            f"{name_prefix}correlator", alpha=alpha, dim=N_correl, dims=correl_dim
        )
        diag = pt.sqrt(1 - pt.sum(r**2, axis=-1))
        inds_l = np.tril_indices(N_correl, k=-1)
        inds_u = np.triu_indices(N_correl, k=1)
        R = pt.zeros((N_correl, N_correl))
        R = pt.set_subtensor(R[np.arange(N_correl), np.arange(N_correl)], diag)
        R = pt.set_subtensor(R[inds_l], r[inds_l[1]])
        R = pt.set_subtensor(R[inds_u], r[inds_u[1] - 1])
        return R


class WithinBlockLKJCorrelatedGP(WithinBlockCorrelatedGPBase):
    """Unobserved variables for within block correlated Gaussian Processes

    This block adds Gaussian Process within a block which are correlated across observed
    features. The correlation prior uses a LKJCorr distribution.

    The config dictionary for this block accepts the following parameters

        nested_hierarchies: sequence of str, optional
            It defines the hierarchy structure for the unobserved variables. It should
            be compatible with that defined in `SortNestedHierarchies` block, meaning it
            can be equal to it or a subset, but should not specify a different hierarchy
            direction. If not specified, a single variable is added.
        name_prefix: str, defaults to "gp"
            Prefix for the unobserved variables.
        parametrization: str, dict[int, str] or dict[str, str], defaluts to "non-centerd"
            Specifies the hierarchical parametrization of the variables. It can be one
            of `non-centered` or `zero-sum`. If a single string is passed, that
            parametrization is used for all levels of the hierarchy.
        parametrized_by_level: bool, defaults to False
            Whether the parametrization dict applies per-level depth (integer keys) or
            per-dim (string keys).
        coef_dims: sequence of str
            Dimension names for the observed features. One correlated Gaussian Process
            will be created for each coordinate in each specified dimension, for each
            level of the hierarchy. If coords={"feature": ("A", "B")} and
            coef_dims = ["feature"], two processes will be added in each level.
            Similarly, this determines the number of scale variables created for each
            level of the hierarchy.
        time_column: str
            Name of the data column which holds the time predictor for the block.
        level_scale_kwargs: dict[int, dict[str, Any]], optional
            Configuration of the scale variables in each level. It can be used to
            specify whether a given scale is fixed at a certain value or learnable,
            in which case the following types of pooling are allowed:
            ["pooled", "partial", "none"]. The prior distribution of learnable scales
            can be specified via the "distribution" and "prior_kwargs" keys. By default,
            scales for the first level as well as intermediate levels with less than
            three groups are not learnable and fixed at 1. The remaining scales are
            given a pooled unit HalfNormal prior by default. See the documentation of
            nested_hierarchy_rvs.make_hierarchical_weights for more details.
        level_kernel_kwargs: dict[int, dict[str, Any]], optional
            Configuration for the Gaussian Process in each level. It can be used to
            define the kernel used via the "kernel" key, and whether a zero-sum
            parametrization is wanted via the "zerosum" key. Additionally, the
            "variance_limit" key controls the number of eigen vectors created. The
            smaller this number, the fewer vectors (and consequently variables) are
            created. By default, an "ExpQuad(1, 1)" kernel is used in each level, with
            "zerosum", except for the 0th level, where "zerosum" is set to False. The
            default  "variance_limit" is 0.95. See the documentation of
             blocks.gp.make_hierarchical_gps_eigenfunctions for more details.
        correlator_kwargs: dict, defaults to {"eta": 1.0}
            The eta argument determines the prior concentration for the correlator
            matrix. See pymc.LKJCorr for more details.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "gp": {
                "nested_hierarchies": ["group", "cage", "ids"],
                "name_prefix": "gp",
                "parametrization": {
                    1: "centered",
                    2. "zero-sum",
                    3. "non-centered",
                }",
                "parametrized_by_level": True,
                "coef_dims": ["feature"],
                "time_column: "bins",
                "level_scale_kwargs": {
                    1: {
                     "learnable": False,
                     "value": 1,
                    },
                    2: {
                        "learnable": True,
                        "pooling": "complete
                    },
                },
                "level_kernel_kwargs": {
                    0: {
                        "zero-sum": False,
                    },
                    1: {
                        "kernel": "ExpQuad(1, 1) + Periodic(1, 1, 1)",
                        "zero-sum": True,
                    },
                    3: {
                        "kernel": "(ExpQuad(1, 1) + Periodic(1, 1, 1) ** 2) * Matern32(1, ls=10)"
                        "variance_limit": 0.5,
                        "zero-sum": True,
                    },
                },
                "correlator_kwargs": {"eta": 2.0},
            },
            ...
        }

        blocks_config = {
            ...
            "gp": WithinBlockCorrelatedGP,
            ...
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    @staticmethod
    def pack_corr(corr_vals, n):
        idx_upper = np.triu_indices(n, 1)
        corr = pt.ones((n, n))
        corr = pt.set_subtensor(corr[idx_upper], corr_vals)
        corr = pt.set_subtensor(corr[idx_upper[::-1]], corr_vals)
        return corr

    @classmethod
    def chol_corr(cls, corr_vals, n):
        return pt.linalg.cholesky(cls.pack_corr(corr_vals, n))

    @classmethod
    def build_correlator_matrix(
        cls, dim: DimName, name_prefix: str = "", eta=1
    ) -> TensorVariable:  # type: ignore
        model = pm.modelcontext(None)
        N_correl = len(model.coords[dim])
        # Since PyMC 6, LKJCorr returns the full correlation matrix instead of
        # the packed vector of upper-triangular values
        corr = pm.LKJCorr(f"{name_prefix}correlator", n=N_correl, eta=eta)
        return pt.linalg.cholesky(corr)
