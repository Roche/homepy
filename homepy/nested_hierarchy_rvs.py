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

from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pymc as pm
from pymc.model import Model
from pytensor import tensor as pt
from pytensor.tensor.variable import TensorVariable

from homepy.nested_hierarchy_utils import DimName, Indexes, NestedHierarchy
from homepy.utils import CenteredNormal, dims_to_tuple

RvsInLevelType = Dict[DimName, List[Tuple[DimName, TensorVariable]]]
ScalesMapping = Dict[DimName, Union[TensorVariable, np.ndarray]]
ParametrizationType = Optional[Union[str, Dict[int, str], Dict[DimName, str]]]


def _make_weight(
    parent: Any,
    depth: int,
    dim_name: DimName,
    level: DimName,
    hierarchy: NestedHierarchy,
    scales: ScalesMapping,
    complete_pooling_scales: ScalesMapping,
    rvs_in_level: RvsInLevelType,
    name_prefix: str,
    coef_dims: Tuple[str, ...],
    **kwargs,
) -> None:
    """Create a weight random variable for a given dimension name in the hierarchy tree.

    This function is called for each node in the hierarchy tree that is not the root and not a leaf.
    It will create weight random variables that are independent across levels. Since the weights
    will target random variables created in the child dimension name levels, we will use the
    next depth level's name in the created RVs.

    Parameters
    ----------
    depth:
        The distance from the root node of the hierarchy tree.
    dim_name:
        The current dimension name.
    level:
        The level in which the current dimension name resides. The ``target_level`` is the level
        that immediately follows this one in depth.
    hierarchy:
        The ``NestedHierarchy`` instance that is running the ``walk_hierarchy`` command.
    scales:
        A dictionary where we will add the weight that is created under the ``dim_name`` key.
    complete_pooling_scales:
        A dictionary where we will add the complete pooling weight that is created under the
        ``target_level`` key.
    rvs_in_level:
        A dictionary with ``target_level`` as keys, and whose values will be a list where we append
        a tuple ``(dim_name, rv)`` that holds the dimension names and corresponding random variables
        of each ``target_level``.
    name_prefix:
        A string prefix to use for the random variable names that are created.
    coef_dims:
        The ``dims`` value that will be supplied to the created random variables.

    Notes
    -----
    This function is intended to be run in intermediate nodes of the hierarchy tree. As such, the
    outputs wont be collected and returned by ``NestedHierarchy.walk_hierarchy``. To bypass this
    problem, the ``scales``, ``rvs_in_level`` and ``complete_pooling_scales`` will be added into
    the dictionary references that are supplied to the callback.
    """
    target_level = hierarchy.depth_to_level[hierarchy.level_depth[level] + 1]
    level_conf = kwargs.get("config", {}).get(depth, {})
    learnable = level_conf.get("learnable", len(hierarchy.levels[target_level]) > 2)
    assert dim_name not in scales, f"Repeated dim_name {dim_name}"
    if target_level not in rvs_in_level:
        rvs_in_level[target_level] = []
    if not learnable:
        scales[dim_name] = np.array(level_conf.get("value", 1.0))
    else:
        pooling = level_conf.get("pooling", "complete")
        distname = level_conf.get("distribution", "HalfNormal")
        dist = getattr(pm, distname)
        prior_kwargs = level_conf.get("prior_kwargs", {})
        if pooling == "complete":
            try:
                scales[dim_name] = complete_pooling_scales[target_level]
            except KeyError:
                rv_name = f"{name_prefix}weight_{target_level}"
                scale = dist(rv_name, dims=coef_dims, **prior_kwargs)
                scales[dim_name] = complete_pooling_scales[target_level] = scale
        elif pooling == "none":
            rv_name = f"{name_prefix}coefs_{dim_name}_weight"
            scale = scales[dim_name] = dist(rv_name, dims=coef_dims, **prior_kwargs)
            rvs_in_level[target_level].append((dim_name, scale))
        elif pooling == "partial":
            try:
                level_scale = complete_pooling_scales[target_level]
            except KeyError:
                level_name = f"{name_prefix}weight_{target_level}"
                level_scale = complete_pooling_scales[target_level] = dist(
                    level_name, **prior_kwargs
                )
            rv_name = f"{name_prefix}coefs_{dim_name}_weight"
            raw = dist(rv_name + "_raw", dims=coef_dims, **prior_kwargs)
            scales[dim_name] = pm.Deterministic(
                rv_name, raw * level_scale, dims=coef_dims
            )
            rvs_in_level[target_level].append((dim_name, raw))
        else:
            raise ValueError(
                f"Pooling type not understood: {pooling}. "
                'Must be one of `"complete"`, `"partial"`, or `"none"`.'
            )


def make_hierarchical_weights(
    hierarchy: NestedHierarchy,
    name_prefix: str = "",
    coef_dims: Optional[Union[str, Sequence[str]]] = None,
    level_kwargs: Optional[Union[Dict[int, Any], Dict]] = None,
) -> Tuple[ScalesMapping, RvsInLevelType]:
    """Create weights (scales) priors for each level in the hierarchy.

    This function defines the prior scales for the hierarchical coefficients created by
    other routines such as `make_hierarchical_coefs` and `make_hierarchical_gps`.
    The number of scales per hierarchy is defined by `coef_dims`.

    Scales can be pooled, partially pooled or completely unpooled and are specified via
    `level_kwargs`.
    1. If `pooled`, the scales in the same hierarchy level will share a common "level"
     prior distribution
    2. If `partial`, each scale will be of the form "level" prior * "individual" prior
    3. If `none`, each scale will follow an "individual" prior distribution

    The prior distribution defaults to a unit HalfNormal, but a different prior can be
    specified by level via the `"distribution"` and `"prior_kwargs"` keys.

    In addition, specific levels of the hierarchy can be defined `"learnable": False` in
    which case the scale will be a numerical constant (default is 1.0) instead of an
    unobserved random variable. The default value of each level can be overriden by
    setting the `"value"` key. Scales for the first level of the hierarchy as well as
    intermediate levels with less than three groups are not learnable. No scales are
    defined or returned for the last level of the hierarchy.

    Returns
    -------
    scale : ScalesMapping
        Dictionary of "standard" dims to prior scales. See `slice_data_by_nested_hierarchies`
        for more information on how the hierarchy and respective standard dims should be created.
    rvs_in_level : RvsInLevelType
        A dictionary that maps from names in the ``nested_hierarchy``that defines the supplied
        ``NestedHierarchy`` class (we will refer to these as levels), to the ``(dim_name, scale)``
        tuple of dimension names and correspoding random variables that were created at each level
        of the hierarchy.

    Examples
    --------
    .. code-block:: python
        level_kwargs = {
            # The elements in the top level of the hierarchy have fixed unit scales (default)
            1: {"learnable": False, "value": 1},
            # Each element in the 2nd level of hierarchy will have its own independent
            # Exponential(lam=2) scale prior
            2: {
                "learnable": True,  # Not neccessary
                "pooling": "none",
                "distribution": "Exponential",
                "prior_kwargs": {"lam": 2},
            },
            # All elements in the 3rd level of the hierarchy will share a common unit
            # Halfnormal prior (default)
            3: {"learnable": True, "pooling": "complete"},
        }

        hierarchy = NestedHierarchy(
            dataset,
            nested_hierarchies=["group", "gender", "cage", "ids"],
        )

        with pm.Model(coords=hierarchy.coords) as model:
            scales, rvs_in_level = make_hierarchical_weights(
                hierarchy=hierarchy,
                level_kwargs=level_kwargs,
            )
    """
    if name_prefix and not name_prefix.endswith("_"):
        name_prefix += "_"

    coef_dims = dims_to_tuple(coef_dims)

    rvs_in_level: RvsInLevelType = {}
    complete_pooling_scales: ScalesMapping = {}
    scales: ScalesMapping = {}
    if level_kwargs is None:
        level_kwargs = {}
    else:
        if not all(isinstance(key, int) for key in level_kwargs.keys()):
            raise TypeError(
                f"All keys of level_kwargs must be integers: {level_kwargs}"
            )
    kwargs = dict(
        name_prefix=name_prefix,
        coef_dims=coef_dims,
        rvs_in_level=rvs_in_level,
        complete_pooling_scales=complete_pooling_scales,
        scales=scales,
        config=level_kwargs,
    )
    hierarchy.walk_hierarchy(
        intermediate_callback=_make_weight, intermediate_kwargs=kwargs
    )
    return scales, rvs_in_level


def _make_root_coef(
    name_prefix: str = "",
    prior_mu: float = 0.0,
    prior_mu_sigma: float = 1.0,
    coef_dims: Optional[str] = None,
    **kwargs,
) -> TensorVariable:
    return pm.Normal(f"{name_prefix}prior_mu", prior_mu, prior_mu_sigma, dims=coef_dims)


def _make_intermediate_coef(
    parent: TensorVariable,
    depth: int,
    ind: int,
    dim_name: str,
    level: DimName,
    hierarchy: NestedHierarchy,
    scales: ScalesMapping,
    model: Model,
    parametrization: ParametrizationType,
    parametrized_by_level: bool,
    name_prefix: str,
    coef_dims: Tuple[str, ...],
    rvs_in_level: RvsInLevelType,
    **kwargs,
) -> TensorVariable:
    """Create a normal coeffcient random variable for a given dimension name in the hierarchy tree.

    This function is called for each node in the hierarchy tree that is not the root and not a leaf.
    It will create normal coefficients taking the coefficients from the parent level as priors for
    the mean, and returning the created coefficient to work as the location for the next level.

    Parameters
    ----------
    parent:
        The random variable that will be used to specify the coefficients prior mean.
    depth:
        The distance from the root node of the hierarchy tree.
    ind:
        The index of the dimension name's coordinate value. This indicates the index of the parent
        value that acts as the coefficients prior location parameter.
    dim_name:
        The current dimension name.
    level:
        The level in which the current dimension name resides. The ``target_level`` is the level
        that immediately follows this one in depth.
    scales:
        A dictionary where we will add the weight that is created under the ``dim_name`` key.
    model:
        The ``pymc.Model`` context.
    parametrization:
        A dictionary that holds the parametrization configuration options as supplied to
        ``make_hierarchical_coefs``
    parametrized_by_level:
        A boolean value that indicates whether the parametrization is defined for each depth of
        the hierarchy tree or it is defined for each ``dim_name``.
    name_prefix:
        A string prefix to use for the random variable names that are created.
    coef_dims:
        The ``dims`` value that will be supplied to the created random variables.
    rvs_in_level:
        A dictionary with ``target_level`` as keys, and whose values will be a list where we append
        a tuple ``(dim_name, rv)`` that holds the dimension names and corresponding random variables
        of each ``target_level``.

    Notes
    -----
    This function is intended to be run in intermediate nodes of the hierarchy tree. As such, the
    outputs wont be collected and returned by ``NestedHierarchy.walk_hierarchy``. To book-keep the
    information of the level each coefficient belongs to, this function appends the created RVs
    into the ``rvs_in_level`` dictionary, under the ``level`` key.
    """
    parent_loc = parent[ind] if depth > 1 else parent
    target_level = hierarchy.depth_to_level[hierarchy.level_depth[level] + 1]
    if target_level not in rvs_in_level:
        rvs_in_level[target_level] = []

    # We can't use a CenteredNormal if dim_name size is 1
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
    if param == "centered":
        rv = pm.Normal(
            f"{name_prefix}coefs_{dim_name}",
            parent_loc,
            sd,
            dims=(dim_name,) + coef_dims,
        )
        rvs_in_level[target_level].append((dim_name, rv))
    elif param == "non-centered":
        raw = pm.Normal(
            f"{name_prefix}coefs_{dim_name}_raw",
            0,
            1,
            dims=(dim_name,) + coef_dims,
        )
        rv = pm.Deterministic(
            f"{name_prefix}coefs_{dim_name}",
            parent_loc + raw * sd,
            dims=(dim_name,) + coef_dims,
        )
        rvs_in_level[target_level].append((dim_name, raw))
    elif param == "zero-sum":
        raw = CenteredNormal(
            f"{name_prefix}coefs_{dim_name}_raw",
            1,
            axis=0,
            dims=(dim_name,) + coef_dims,
        )
        rv = pm.Deterministic(
            f"{name_prefix}coefs_{dim_name}",
            parent_loc + raw * sd,
            dims=(dim_name,) + coef_dims,
        )
        rvs_in_level[target_level].append((dim_name, model[raw.name + "_truncated_"]))
    else:
        raise ValueError(
            f"parameterization must be one of [centered, non-centered, zero-sum], but got {param}"
        )
    return rv


def _make_leaf_coef(
    parent: TensorVariable, ind: int, depth: int, subtree: Indexes, **kwargs
) -> Tuple[TensorVariable, Indexes]:
    return (parent[ind] if depth > 1 else parent, subtree)


def make_hierarchical_coefs(
    hierarchy: NestedHierarchy,
    prior_mu: float = 0,
    prior_mu_sigma: float = 1,
    name_prefix: str = "",
    coef_dims: Optional[Union[str, Sequence[str]]] = None,
    parametrization: Optional[Union[str, Dict[int, str], Dict[str, str]]] = None,
    parametrized_by_level: bool = False,
    level_scale_kwargs: Optional[Union[Dict[int, Any], Dict]] = None,
) -> Tuple[Dict[pt.TensorVariable, Indexes], RvsInLevelType, RvsInLevelType]:
    """Create coefficient priors for each level in the hierarchy.

    This function is used to define the hierarchical prior coefficients of needed in
    likelihood blocks such as `BaselineActivity`. The number of coefficients per
    hierarchy level is defined by `coef_dims`.

    Level coefficients can be specified in a centered or non-centered paramaterization
    depending on `parametrization`, which can be applied per level or per dim depending
    on `parametrized_by_level`:
    1. If `centered`, the level coefficients follow a Normal prior distribution of the
     form `Normal(parent_level_prior, level_scale)`
    2. If `non-centered`, the level coefficients follow a NonCentered normal prior
     distribution of the form `parent_level_prior + ZeroSumNormal(0, 1) * level_scale.
     See `CenteredNormal` for more details on the ZeroSumNormal.

    The `parent_level_prior` is the coefficient prior of the previous hierarchy level.
    The top level prior follows a `Normal(prior_mu, prior_sigma)` distribution. The
    `level_scales` are created by an internal call to `make_hierarchical_weights`, using
    the parametrization in `level_scale_kwargs`

    The non-centered parametrization is only applicable when there is more than one
    element in that level of the hierarchy. When applicable, the non-centered
    parametrization is the one used by default. A ValueError will be raised when
    manually attempting to use it in a level that has a single element.

    Returns
    -------
    leaf_coefficients : dict
        Dictionary of coefficients at the bottom level of the hierarchy and respective
        indexes. See `slice_data_by_nested_hierarchies` for more information on how the
        hierarchy indexes are created.
    coef_rvs_in_level : dict
        A dictionary that maps from names in the ``nested_hierarchy``that defines the supplied
        ``NestedHierarchy`` class (we will refer to these as levels), to the ``(dim_name, coef)``
        tuple of dimension names and correspoding random variables that were created at each level
        of the hierarchy.
    weight_rvs_in_level : dict
        A dictionary that maps from names in the ``nested_hierarchy``that defines the supplied
        ``NestedHierarchy`` class (we will refer to these as levels), to the ``(dim_name, scale)``
        tuple of dimension names and correspoding random variables that were created at each level
        of the hierarchy.

    Examples
    --------
    .. code-block:: python
        parametrization = {
            1: "centered",
            2. "centered",
            3. "non-centered"
        }

        hierarchy = NestedHierarchy(
            dataset,
            nested_hierarchies=["group", "week", "cage", "ids"],
        )

        with pm.Model(coords=hierarchy.coords) as model:
            leaf_coefficients, coefs_in_level, scales_in_level = make_hierarchical_coefs(
                hierarchy=hierarchy,
                prior_mu: float = 0,  # Prior mean for first level of the hierarchy
                prior_mu_sigma: float = 1,  # Prior sigma for first level of the hierarchy
                level_kwargs=level_kwargs,
                parametrized_by_level=True
                level_scale_kwargs = {...}
            )
    """
    model = pm.modelcontext(None)
    name_prefix = (
        name_prefix + "_"
        if len(name_prefix) > 0 and not name_prefix.endswith("_")
        else name_prefix
    )
    coef_dims = dims_to_tuple(coef_dims)
    scales, scales_in_level = make_hierarchical_weights(
        hierarchy=hierarchy,
        name_prefix=name_prefix,
        coef_dims=coef_dims,
        level_kwargs=level_scale_kwargs,
    )
    coefs_in_level: RvsInLevelType = {}

    root_kwargs = dict(
        name_prefix=name_prefix,
        prior_mu=prior_mu,
        prior_mu_sigma=prior_mu_sigma,
        coef_dims=coef_dims,
    )

    if isinstance(parametrization, dict):
        correct_type = int if parametrized_by_level else str
        if not all(isinstance(key, correct_type) for key in parametrization.keys()):
            raise TypeError(
                f"All keys of parametrization must be of type {correct_type}: {parametrization}"
            )

    intermediate_kwargs = dict(
        scales=scales,
        model=model,
        parametrization=parametrization,
        parametrized_by_level=parametrized_by_level,
        name_prefix=name_prefix,
        coef_dims=coef_dims,
        rvs_in_level=coefs_in_level,
    )

    coefs = hierarchy.walk_hierarchy(
        root_callback=_make_root_coef,
        intermediate_callback=_make_intermediate_coef,
        leaf_callback=_make_leaf_coef,
        root_kwargs=root_kwargs,
        intermediate_kwargs=intermediate_kwargs,
    )
    return dict(coefs), coefs_in_level, scales_in_level
