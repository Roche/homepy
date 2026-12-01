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
from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import xarray as xr

try:
    from numpy.lib.array_utils import normalize_axis_index  # numpy >= 2.0
except ImportError:  # pragma: no cover - numpy < 2.0
    from numpy.core.multiarray import normalize_axis_index
from pytensor import tensor as pt

if TYPE_CHECKING:
    from homepy.models import Model


def dims_to_tuple(dims: Optional[Union[str, Sequence[str]]]) -> Tuple[str, ...]:
    if dims is None:
        return ()
    if isinstance(dims, str):
        return (dims,)
    else:
        return tuple(dims)


def make_sum_zero_hh(N: int) -> np.ndarray:
    """
    Build a householder transformation matrix that maps e_1 to a vector of all 1s.
    """
    e_1 = np.zeros(N)
    e_1[0] = 1
    a = np.full((N,), 1 / np.sqrt(N))
    v = a - e_1
    v /= np.sqrt(v @ v)
    return np.eye(N) - 2 * np.outer(v, v)


def CenteredNormal(
    name: str, sigma, dims: Sequence[str], *, axis: int = -1
) -> pt.TensorVariable:
    """Create a tensor of scalar normal variables that are constrained to sum to zero
    along a given axis."""
    model = pm.modelcontext(None)
    ndim = len(dims)
    axis = normalize_axis_index(axis, ndim)
    transpose_order = list(range(ndim))
    transpose_order[axis] = ndim - 1
    transpose_order[ndim - 1] = axis
    dim = dims[axis]
    dims_pre = [d for i, d in enumerate(dims) if i != axis]
    dim_trunc = f"{dim}_truncated_"
    (axis_size,) = model.shape_from_dims((dim,))
    if axis_size <= 1:
        raise ValueError(
            f"Axis size must be larger than 1, size={axis_size}, axis={axis}"
        )
    if dim_trunc not in model.coords:
        model.add_coords({dim_trunc: pd.RangeIndex(axis_size - 1)})
    raw = pm.Normal(f"{name}_truncated_", dims=tuple(dims_pre) + (dim_trunc,))
    Q = make_sum_zero_hh(axis_size)
    draws = sigma * pt.dot(raw, Q[:, 1:].T).dimshuffle(transpose_order)
    return pm.Deterministic(name, draws, dims=dims)


def number_free_parameters(model: Union["Model", pm.Model]) -> int:
    """Calculate number of free parameters in a Model.

    This function considers the number of parameters in the "unconstrained" space
    used in sampling. For example a Dirichlet distribution with default Simplex transform
    will have np.prod(shape[..., :-1]) free parameters.
    """
    if not isinstance(model, pm.Model):
        model = model.model

    ip = model.initial_point()
    rvs = model.value_vars

    free_parameters = 0
    for rv in rvs:
        rv_shape = ip[rv.name].shape
        free_parameters += np.prod(rv_shape)
    return int(free_parameters)


def number_observed_datapoints(model: Union["Model", pm.Model]) -> int:
    """Calculate number of observed datapoints in a Model.

    This function considers the total number of datapoints that are used to condition
    the model (i.e., the likeliihod). This function ignores whether some of them datapoints
    may be redundant, such as in a Dirichlet likelihood, where the last value of the
    support dimension is completely determined once we know all the previous values.
    """
    if not isinstance(model, pm.Model):
        model = model.model

    observed_datapoints = 0
    for rv in model.observed_RVs:
        rv_shape = rv.tag.observations.data.shape
        observed_datapoints += np.prod(rv_shape)
    return int(observed_datapoints)


def compute_scalar_log_likelihood(
    model: Union["Model", pm.Model], idata: xr.DataTree
) -> np.ndarray:
    """Compute model scalar log-likelihood per draw in the posterior group"""
    if not isinstance(model, pm.Model):
        model = model.model

    if model.potentials:
        warnings.warn(
            "Model contains Potentials. These will not be considered in the log-likelihood computation",
            UserWarning,
        )

    # We need new value vars without transforms
    rv_values = {rv: rv.clone() for rv in model.free_RVs}
    free_RVs = list(rv_values.keys())
    for observed in model.observed_RVs:
        rv_values[observed] = model.rvs_to_values[observed]

    # Get conditional logps for all variables
    logp_dict = pm.logprob.conditional_logp(rv_values)

    # Extract only the observed RVs' logps
    # conditional_logp returns a dict keyed by the value variables, not the RVs
    log_like_vars = [
        logp_dict[model.rvs_to_values[observed]] for observed in model.observed_RVs
    ]

    log_like = pt.sum([pt.sum(log_like_var) for log_like_var in log_like_vars])

    log_like_fn = pm.pytensorf.compile(
        inputs=list(rv_values.values())[: len(free_RVs)],
        outputs=log_like,
        on_unused_input="ignore",
    )

    posterior = idata.posterior.dataset.stack(sample=("chain", "draw"))
    var_values = [posterior[var.name] for var in free_RVs]

    log_like = np.array(
        [
            log_like_fn(
                *(var_value.sel(sample=sample).values for var_value in var_values)
            )
            for sample in posterior.sample
        ]
    )

    return log_like


def get_model_logp_function(model):
    if not isinstance(model, pm.Model):
        model = model.model

    # We need new value vars without transforms
    rv_values = {rv: rv.clone() for rv in model.free_RVs}
    free_RVs = list(rv_values.keys())
    for observed in model.observed_RVs:
        rv_values[observed] = model.rvs_to_values[observed]

    # Get conditional logps and sum them for joint logp
    logp_dict = pm.logprob.conditional_logp(rv_values)
    logp = pt.sum([pt.sum(lp) for lp in logp_dict.values()])

    logp_fn = pm.pytensorf.compile(
        inputs=list(rv_values.values())[: len(free_RVs)],
        outputs=logp,
        on_unused_input="ignore",
    )

    return logp_fn


def find_changed_free_rv_names(from_model: pm.Model, to_model: pm.Model):
    """Find names of free RVs that are new or have changed shape between two models"""

    def eval_rv_shapes(model):
        rv_names = [rv.name for rv in model.free_RVs]
        shapes = [rv.shape for rv in model.free_RVs]
        shapes_eval = pytensor.function([], shapes, mode="FAST_COMPILE")()
        return {rv_name: tuple(shape) for rv_name, shape in zip(rv_names, shapes_eval)}

    new_rvs_in_test_model = tuple(
        sorted(
            {rv.name for rv in to_model.basic_RVs}
            - {rv.name for rv in from_model.basic_RVs}
        )
    )
    train_model_rv_shapes = eval_rv_shapes(from_model)
    test_model_rv_shapes = eval_rv_shapes(to_model)
    changed_rvs_in_test_model = tuple(
        rv
        for rv, shape in test_model_rv_shapes.items()
        if (rv in train_model_rv_shapes and shape != train_model_rv_shapes[rv])
    )
    return new_rvs_in_test_model + changed_rvs_in_test_model
