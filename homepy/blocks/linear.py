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

import warnings
from typing import Any, Dict, Optional, Sequence, Union

import arviz as az
import arviz_plots as azp
import numpy as np
import pymc as pm
import xarray as xr
from arviz_base import rc_context
from pandas import Index
from pytensor import tensor as pt

from homepy.blocks.base import ModelBlock
from homepy.nested_hierarchy_rvs import make_hierarchical_coefs
from homepy.nested_hierarchy_utils import NestedHierarchy

__all__ = [
    "SummaryCalculator",
    "BaselineActivity",
    "LinearLongTermTrend",
    "QuadraticLongTermTrend",
]


def _plot_dist_all(idata, var_names):
    """Plot the marginal distribution of every selected variable.

    ArviZ >= 1 raises when the number of subplots exceeds
    ``rcParams["plot.max_subplots"]`` (40 by default), whereas the old
    ``arviz.plot_posterior`` only warned. Raise the limit so that all
    requested variables are plotted.
    """
    n_subplots = sum(
        max(int(np.prod(idata.posterior[name].shape[2:])), 1) for name in var_names
    )
    with rc_context(rc={"plot.max_subplots": max(40, n_subplots)}):
        return azp.plot_dist(idata, var_names=list(var_names))


class SummaryCalculator(ModelBlock):
    def calculate_relative_difference(
        self,
        idata,
        name_prefix=None,
        main_effect=None,
        reference=None,
    ):
        hierarchy = self.hierarchy
        if name_prefix is None:
            name_prefix = self.name_prefix
        if main_effect is None:
            main_effect = hierarchy.nested_hierarchies[0]
        if main_effect not in hierarchy.coords:
            raise ValueError(
                f"Unknown main effect {main_effect:!r}. "
                f"Known values are {list(hierarchy.coords)}"
            )
        if reference is None:
            reference = self.hierarchy.coords[main_effect][0]
        node = self.hierarchy.dim_name_to_node["group"]
        collected_random_effects = set()

        def step(prev_value, level, **kwargs):
            collected_random_effects.add(level)

        self.hierarchy.walk_hierarchy(
            node, intermediate_callback=step, leaf_callback=step
        )
        random_effects = list(collected_random_effects)

        name_prefix = (
            name_prefix + "_"
            if len(name_prefix) > 0 and not name_prefix.endswith("_")
            else name_prefix
        )
        random_effects_weights = []
        for random_effect in random_effects:
            try:
                random_effects_weights.append(
                    idata.posterior[f"{name_prefix}weight_{random_effect}"]
                )
            except Exception:
                random_effects_weights.append(1.0)
        if random_effects_weights:
            denom = np.sqrt(sum(v**2 for v in random_effects_weights))
        else:
            denom = 1
        main_effect_coefs = f"{name_prefix}coefs_{main_effect}"
        not_reference = idata.posterior.coords[main_effect] != reference
        return (
            (
                idata.posterior[main_effect_coefs].sel({main_effect: not_reference})
                - idata.posterior[main_effect_coefs].sel({main_effect: reference})
            )
            / denom
        ).rename(f"{name_prefix}relative_difference")

    def summary_coefficients(
        self,
        idata,
        name_prefix=None,
        kind="stats",
        **kwargs,
    ):
        name_prefix = name_prefix or self.name_prefix
        intercept_vars = [n for n in idata.posterior if n.startswith(name_prefix)]
        coefs = [
            n
            for n in intercept_vars
            if "coefs" in n
            and not (n.endswith("raw") or n.endswith("truncated_"))
            and "weight" not in n
        ]
        if len(coefs) > 0:
            return az.summary(idata, var_names=coefs, kind=kind)

    def summary_weights(
        self,
        idata,
        name_prefix=None,
        kind="stats",
        **kwargs,
    ):
        name_prefix = name_prefix or self.name_prefix
        intercept_vars = [n for n in idata.posterior if n.startswith(name_prefix)]
        coefs = [
            n
            for n in intercept_vars
            if "coefs" in n
            and not (n.endswith("raw") or n.endswith("truncated_"))
            and "weight" not in n
        ]
        weights = [n for n in intercept_vars if n not in coefs and "weight" in n]
        if len(weights) > 0:
            return az.summary(idata, var_names=weights, kind=kind)

    def summary_relative_difference(
        self,
        idata,
        name_prefix=None,
        main_effect=None,
        reference=None,
        kind="stats",
        **kwargs,
    ):
        relative_difference = self.calculate_relative_difference(
            idata,
            name_prefix=name_prefix,
            main_effect=main_effect,
            reference=reference,
        )
        return az.summary(relative_difference, kind=kind)

    def plot_coefficients(
        self,
        idata,
        name_prefix=None,
        **kwargs,
    ):
        name_prefix = name_prefix or self.name_prefix
        intercept_vars = [n for n in idata.posterior if n.startswith(name_prefix)]
        coefs = [
            n
            for n in intercept_vars
            if "coefs" in n
            and not (n.endswith("raw") or n.endswith("truncated_"))
            and "weight" not in n
        ]
        if len(coefs) > 0:
            return _plot_dist_all(idata, coefs)

    def plot_weights(
        self,
        idata,
        name_prefix=None,
        **kwargs,
    ):
        name_prefix = name_prefix or self.name_prefix
        intercept_vars = [n for n in idata.posterior if n.startswith(name_prefix)]
        coefs = [
            n
            for n in intercept_vars
            if "coefs" in n
            and not (n.endswith("raw") or n.endswith("truncated_"))
            and "weight" not in n
        ]
        weights = [n for n in intercept_vars if n not in coefs and "weight" in n]
        if len(weights) > 0:
            return _plot_dist_all(idata, weights)

    def plot_relative_difference(
        self,
        idata,
        name_prefix=None,
        main_effect=None,
        reference=None,
        ref_val=0,
        **kwargs,
    ):
        relative_difference = self.calculate_relative_difference(
            idata,
            name_prefix=name_prefix,
            main_effect=main_effect,
            reference=reference,
        )
        pc = azp.plot_dist(
            xr.DataTree.from_dict({"posterior": relative_difference.to_dataset()})
        )
        if ref_val is not None:
            for axes in pc.viz["plot"].dataset.data_vars.values():
                for ax in np.ravel(axes.values):
                    ax.axvline(ref_val, color="C1", linestyle="--")
        return pc


class BaselineActivity(SummaryCalculator):
    """Unobserved variables for a baseline term (intercept)

    The config dictionary for this block accepts the following parameters

        nested_hierarchies: sequence of str, optional
            It defines the hierarchy structure for the unobserved variables. It should
            be compatible with that defined in `SortNestedHierarchies` block, meaning it
            can be equal to it or a subset, but should not specify a different hierarchy
            direction. If not specified, a single variable is added.
        name_prefix: str, defaults to "intercept"
            Prefix for the unobserved variables.
        prior_mu: float, defaults to 0
            Mean of the normally distributed top level prior.
        prior_mu_sigma: float, defaults to 1
            Standard deviation of the normally distributed top level prior
        parametrization: str, dict[int, str] or dict[str, str], optional
            Specifies the hierarchical parametrization of the variables. It can be one
            of `centered`, `non-centered` or `zero-sum`. If a single string is passed,
            the same parametrization is used for all levels of the hierarchy. Defaults
            to `non-centered` if there is more than one group at that level.
        parametrized_by_level: bool, defaults to False
            Whether the parametrization dict applies per-level depth (integer keys) or
            per-dim (string keys).
        coef_dims: sequence of str, optional
            Dimension names for the observed features. One coefficient will be created
            for each coordinate in each specified dimension, for each level of the
            hierarchy. If coords={"feature": ("A", "B")} and coef_dims = ["feature"],
            two variables will be added in each level. If not specified, a single
            variable will be created per level. Similarly, this determines the number
            of scale variables created for each level of the hierarchy.
        level_scale_kwargs: dict[int, dict[str, Any]], optional
            Configuration of the scale variables in each level. It can be used to
            specify whether a given scale is fixed at a certain value or learnable,
            in which case the following types of pooling are allowed:
            ["pooled", "partial", "none"]. The prior distribution of learnable scales
            can be specified via the "distribution" and "prior_kwargs" keys. By default,
            scales for the first level as well as intermediate levels with less than
            three groups are not learnable and fixed at 1. The remaining scales are
            given a pooled unit HalfNormal prior by default.

    See the documentation of nested_hierarchy_rvs.make_hierarchical_coefs and
    nested_hierarchy_rvs.make_hierarchical_weights for more details on the hierarchical
    parametrization of the variables.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "baseline": {
                "nested_hierarchies": ["group", "gender", "cage", "ids"],
                "name_prefix": "baseline",
                "prior_mu": 0,
                "prior_mu_sigma: 1,
                "parametrization": {
                    1: "centered",
                    2. "centered",
                    3. "non-centered",
                }",
                "parametrized_by_level": True,
                "coef_dims": ["feature"],
                "level_scale_kwargs": {
                    1: {
                     "learnable": False,
                     "value": 1,
                    },
                    2: {
                        "learnable": True,
                        "pooling": "complete
                    },
                    3: {
                        "learnable": True,
                        "pooling": "none",
                        "distribution": "Exponential",
                        "prior_kwargs": {"lam": 2},
                    },
                },
            },
            ...
        }

        blocks_config = {
            ...
            "baseline": BaselineActivity,
            ...
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    default_config_key = "baseline_activity"

    def make_latent_rvs(self, *, data=None, config=None):
        conf = self.read_config(config)
        return self.make_intercept_component(data, **conf)

    def make_intercept_component(
        self,
        data,
        nested_hierarchies=None,
        name_prefix: str = "intercept",
        prior_mu: float = 0,
        prior_mu_sigma: float = 1,
        level_scale_kwargs: Optional[Union[Dict[int, Any], Dict]] = None,
        *,
        parametrization: Optional[Union[str, Dict[int, str], Dict[str, str]]] = None,
        parametrized_by_level: bool = False,
        coef_dims: Optional[Union[str, Sequence[str]]] = None,
        model=None,
    ):
        model = pm.modelcontext(model=model)
        hierarchy = self.hierarchy = NestedHierarchy(
            data, nested_hierarchies=nested_hierarchies
        )
        self.name_prefix = name_prefix

        for dim, coords in hierarchy.coords.items():
            if dim not in model.coords:
                model.add_coords({dim: coords})

        rv_inds, coefs_in_level, scales_in_level = make_hierarchical_coefs(
            hierarchy,
            prior_mu=prior_mu,
            prior_mu_sigma=prior_mu_sigma,
            name_prefix=name_prefix,
            coef_dims=coef_dims,
            parametrization=parametrization,
            parametrized_by_level=parametrized_by_level,
            level_scale_kwargs=level_scale_kwargs,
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
        for rv, inds in rv_inds.items():
            if isinstance(inds, Index):
                inds = inds.values
            log_mu = pt.set_subtensor(log_mu[inds], rv)
        self.level_random_effects = {
            "coefficient": coefs_in_level,
            "scale": scales_in_level,
        }
        return log_mu


class LinearLongTermTrend(SummaryCalculator):
    """Unobserved variables for a linear time coefficient (slope)

    This block adds a linear term over time.

    The config dictionary for this block accepts the following parameters

        nested_hierarchies: sequence of str, optional
            It defines the hierarchy structure for the unobserved variables. It should
            be compatible with that defined in `SortNestedHierarchies` block, meaning it
            can be equal to it or a subset, but should not specify a different hierarchy
            direction. If not specified, a single variable is added.
        name_prefix: str, defaults to "long_term_slope"
            Prefix for the unobserved variables.
        prior_mu: float, defaults to 0
            Mean of the normally distributed top level prior.
        prior_mu_sigma: float, defaults to 1
            Standard deviation of the normally distributed top level prior
        parametrization: str, dict[int, str] or dict[str, str], optional
            Specifies the hierarchical parametrization of the variables. It can be one
            of `centered`, `non-centered` or `zero-sum`. If a single string is passed,
            the same parametrization is used for all levels of the hierarchy. Defaults
            to `non-centered` if there is more than one group at that level.
        parametrized_by_level: bool, defaults to False
            Whether the parametrization dict applies per-level depth (integer keys) or
            per-dim (string keys).
        coef_dims: sequence of str, optional
            Dimension names for the observed features. One coefficient will be created
            for each coordinate in each specified dimension, for each level of the
            hierarchy. If coords={"feature": ("A", "B")} and coef_dims = ["feature"],
            two variables will be added in each level. If not specified, a single
            variable will be created per level. Similarly, this determines the number
            of scale variables created for each level of the hierarchy.
        time_column: str
            Name of the data column which holds the time predictor.
        level_scale_kwargs: dict[int, dict[str, Any]], optional
            Configuration of the scale variables in each level. It can be used to
            specify whether a given scale is fixed at a certain value or learnable,
            in which case the following types of pooling are allowed:
            ["pooled", "partial", "none"]. The prior distribution of learnable scales
            can be specified via the "distribution" and "prior_kwargs" keys. By default,
            scales for the first level as well as intermediate levels with less than
            three groups are not learnable and fixed at 1. The remaining scales are
            given a pooled unit HalfNormal prior by default.

    See the documentation of nested_hierarchy_rvs.make_hierarchical_coefs and
    nested_hierarchy_rvs.make_hierarchical_weights for more details on the hierarchical
    parametrization of the variables.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "li": {
                "nested_hierarchies": ["group", "gender", "cage", "ids"],
                "name_prefix": "linear_term",
                "prior_mu": 0,
                "prior_mu_sigma: 1,
                "parametrization": {
                    1: "centered",
                    2. "centered",
                    3. "non-centered",
                }",
                "parametrized_by_level": True,
                "coef_dims": ["feature"],
                "time_column": "normalized_time",
                "level_scale_kwargs": {
                    1: {
                     "learnable": False,
                     "value": 1,
                    },
                    2: {
                        "learnable": True,
                        "pooling": "complete
                    },
                    3: {
                        "learnable": True,
                        "pooling": "none",
                        "distribution": "Exponential",
                        "prior_kwargs": {"lam": 2},
                    },
                },
            },
            ...
        }

        blocks_config = {
            ...
            "linear_term": LinearLongTerm,
            ...
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    default_config_key = "linear_long_term_trend"

    def make_latent_rvs(self, *, data=None, config=None):
        conf = self.read_config(config)
        return self.make_long_term_component(data, **conf)

    def make_long_term_component(
        self,
        data,
        nested_hierarchies=None,
        name_prefix="long_term_slope",
        prior_mu=0,
        prior_mu_sigma=1,
        level_scale_kwargs=None,
        *,
        parametrization=None,
        parametrized_by_level=False,
        coef_dims=None,
        time_column=None,
        model=None,
    ):
        if time_column is None:
            warnings.warn(
                "LinearLongTermTrend block now requires an explicit time_column to be "
                "specified in the config dictionary. Not specifying it will raise an "
                "error in the future."
                "\n\tDefaulting to `(data.week - data.week.min() + data.bins / 144 / 7)`",
                FutureWarning,
            )
            time = (data.week - data.week.min() + data.bins / 144 / 7).values
        else:
            time = data[time_column].values

        model = pm.modelcontext(model=model)
        hierarchy = self.hierarchy = NestedHierarchy(
            data, nested_hierarchies=nested_hierarchies
        )
        self.name_prefix = name_prefix

        for dim, coords in hierarchy.coords.items():
            if dim not in model.coords:
                model.add_coords({dim: coords})

        rv_inds, coefs_in_level, scales_in_level = make_hierarchical_coefs(
            hierarchy,
            prior_mu=prior_mu,
            prior_mu_sigma=prior_mu_sigma,
            name_prefix=name_prefix,
            coef_dims=coef_dims,
            parametrization=parametrization,
            parametrized_by_level=parametrized_by_level,
            level_scale_kwargs=level_scale_kwargs,
        )
        if coef_dims is None:
            log_mu = pt.zeros((len(model.coords["observation"]),))
            for rv, inds in rv_inds.items():
                if isinstance(inds, Index):
                    inds = inds.values
                log_mu = pt.set_subtensor(log_mu[inds], rv * time[inds])
        else:
            ds = coef_dims if not isinstance(coef_dims, str) else [coef_dims]
            log_mu = pt.zeros(
                tuple(
                    [len(model.coords["observation"])]
                    + [len(model.coords[d]) for d in ds]
                )
            )
            for rv, inds in rv_inds.items():
                if isinstance(inds, Index):
                    inds = inds.values
                log_mu = pt.set_subtensor(log_mu[inds], rv * time[inds, None])
        self.level_random_effects = {
            "coefficient": coefs_in_level,
            "scale": scales_in_level,
        }
        return log_mu


class QuadraticLongTermTrend(SummaryCalculator):
    """Unobserved variables for a quadratic time coefficient (curved slope)

    This block adds a quadratic term over time.

    The config dictionary for this block accepts the following parameters

        nested_hierarchies: sequence of str, optional
            It defines the hierarchy structure for the unobserved variables. It should
            be compatible with that defined in `SortNestedHierarchies` block, meaning it
            can be equal to it or a subset, but should not specify a different hierarchy
            direction. If not specified, a single variable is added.
        name_prefix: str, defaults to "long_term_slope"
            Prefix for the unobserved variables.
        prior_mu: float, defaults to 0
            Mean of the normally distributed top level prior.
        prior_mu_sigma: float, defaults to 1
            Standard deviation of the normally distributed top level prior
        parametrization: str, dict[int, str] or dict[str, str], optional
            Specifies the hierarchical parametrization of the variables. It can be one
            of `centered`, `non-centered` or `zero-sum`. If a single string is passed,
            the same parametrization is used for all levels of the hierarchy. Defaults
            to `non-centered` if there is more than one group at that level.
        parametrized_by_level: bool, defaults to False
            Whether the parametrization dict applies per-level depth (integer keys) or
            per-dim (string keys).
        coef_dims: sequence of str, optional
            Dimension names for the observed features. One coefficient will be created
            for each coordinate in each specified dimension, for each level of the
            hierarchy. If coords={"feature": ("A", "B")} and coef_dims = ["feature"],
            two variables will be added in each level. If not specified, a single
            variable will be created per level. Similarly, this determines the number
            of scale variables created for each level of the hierarchy.
        time_column: str
            Name of the data column which holds the time predictor.
        level_scale_kwargs: dict[int, dict[str, Any]], optional
            Configuration of the scale variables in each level. It can be used to
            specify whether a given scale is fixed at a certain value or learnable,
            in which case the following types of pooling are allowed:
            ["pooled", "partial", "none"]. The prior distribution of learnable scales
            can be specified via the "distribution" and "prior_kwargs" keys. By default,
            scales for the first level as well as intermediate levels with less than
            three groups are not learnable and fixed at 1. The remaining scales are
            given a pooled unit HalfNormal prior by default.

    See the documentation of nested_hierarchy_rvs.make_hierarchical_coefs and
    nested_hierarchy_rvs.make_hierarchical_weights for more details on the hierarchical
    parametrization of the variables.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "li": {
                "nested_hierarchies": ["group", "gender", "cage", "ids"],
                "name_prefix": "quadratic_term",
                "prior_mu": 0,
                "prior_mu_sigma: 1,
                "parametrization": {
                    1: "centered",
                    2. "centered",
                    3. "non-centered",
                }",
                "parametrized_by_level": True,
                "coef_dims": ["feature"],
                "time_column": "normalized_time",
                "level_scale_kwargs": {
                    1: {
                     "learnable": False,
                     "value": 1,
                    },
                    2: {
                        "learnable": True,
                        "pooling": "complete
                    },
                    3: {
                        "learnable": True,
                        "pooling": "none",
                        "distribution": "Exponential",
                        "prior_kwargs": {"lam": 2},
                    },
                },
            },
            ...
        }

        blocks_config = {
            ...
            "quadratic_term": QuadraticLongTermTrend,
            ...
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    default_config_key = "quadratic_long_term_trend"

    def make_latent_rvs(self, *, data=None, config=None):
        conf = self.read_config(config)
        return self.make_long_term_component(data, **conf)

    def make_long_term_component(
        self,
        data,
        nested_hierarchies=None,
        name_prefix="long_term_curvature",
        prior_mu=0,
        prior_mu_sigma=1,
        level_scale_kwargs=None,
        *,
        parametrization=None,
        parametrized_by_level=False,
        coef_dims=None,
        time_column=None,
        model=None,
        **kwargs,
    ):
        if time_column is None:
            warnings.warn(
                "QuadraticLongTermTrend block now requires an explicit time_column to be "
                "specified in the config dictionary. Not specifying it will raise an "
                "error in the future."
                "\n\tDefaulting to `(data.week - data.week.min() + data.bins / 144 / 7)`",
                FutureWarning,
            )
            time = (data.week - data.week.min() + data.bins / 144 / 7).values
        else:
            time = data[time_column].values

        model = pm.modelcontext(model=model)
        hierarchy = self.hierarchy = NestedHierarchy(
            data, nested_hierarchies=nested_hierarchies
        )
        self.name_prefix = name_prefix

        for dim, coords in hierarchy.coords.items():
            if dim not in model.coords:
                model.add_coords({dim: coords})

        rv_inds, coefs_in_level, scales_in_level = make_hierarchical_coefs(
            hierarchy,
            prior_mu=prior_mu,
            prior_mu_sigma=prior_mu_sigma,
            name_prefix=name_prefix,
            coef_dims=coef_dims,
            parametrization=parametrization,
            parametrized_by_level=parametrized_by_level,
            level_scale_kwargs=level_scale_kwargs,
        )
        if coef_dims is None:
            log_mu = pt.zeros((len(model.coords["observation"]),))
            for rv, inds in rv_inds.items():
                if isinstance(inds, Index):
                    inds = inds.values
                log_mu = pt.set_subtensor(log_mu[inds], rv * time[inds] ** 2)
        else:
            ds = coef_dims if not isinstance(coef_dims, str) else [coef_dims]
            log_mu = pt.zeros(
                tuple(
                    [len(model.coords["observation"])]
                    + [len(model.coords[d]) for d in ds]
                )
            )
            for rv, inds in rv_inds.items():
                if isinstance(inds, Index):
                    inds = inds.values
                log_mu = pt.set_subtensor(log_mu[inds], rv * time[inds, None] ** 2)
        self.level_random_effects = {
            "coefficient": coefs_in_level,
            "scale": scales_in_level,
        }
        return log_mu
