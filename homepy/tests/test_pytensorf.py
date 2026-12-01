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


import pytensor
import numpy as np

from pytensor import tensor as pt
from pytensor.graph.basic import equal_computations
from pytensor.tensor.variable import TensorConstant
from homepy.pytensorf import clone_replace_rv_consistent, resampled_as_non_centered


def test_resampled_as_non_centered():
    # Centered model
    a = pt.random.normal(loc=0, scale=1, name="a")
    b = pt.scalar(name="b")
    c = pt.random.normal(loc=a, scale=b, name="c")
    outputs = [c]
    resampled_vars = [[c]]
    free_RVs = [a, b, c]
    new_outputs_centered, new_free_RVs, new_resampled_vars = resampled_as_non_centered(
        outputs, resampled_vars=resampled_vars, free_RVs=free_RVs
    )
    assert [[rv.name for rv in rvs] for rvs in new_resampled_vars] == [["c_raw"]]
    assert {rv.name for rv in new_free_RVs} == {"a", "b", "c_raw"}

    # Non centered model
    c2 = pt.random.normal(
        loc=0,
        scale=1,
        name="c_raw",
        rng=new_free_RVs[-1].owner.inputs[
            0
        ],  # Set it to the same rng to make equal_computations happy
    )
    outputs = [
        b * c2 + a
    ]  # This has to follow the same order of operations to make equal_computations happy
    resampled_vars = [[c2]]
    free_RVs = [a, b, c2]
    (
        non_centered_outputs,
        non_centered_free_RVs,
        non_centered_resampled_vars,
    ) = resampled_as_non_centered(outputs, resampled_vars=resampled_vars, free_RVs=free_RVs)
    assert non_centered_free_RVs == free_RVs
    assert non_centered_resampled_vars == resampled_vars
    assert equal_computations(new_outputs_centered, non_centered_outputs)


def test_clone_replace_rv_consistent():
    rng = pytensor.shared(np.random.default_rng())
    a = pt.random.normal(name="a")
    x = pt.random.normal(loc=a, rng=rng, name="x")
    b = pt.scalar(name="b")
    c = x + b
    c.name = "c"

    (new_x, new_c) = clone_replace_rv_consistent([x, c], free_RVs=[a], replace={b: 0})
    new_x_rng, *new_x_non_rng_inputs = new_x.owner.inputs

    # Variables are not the same
    assert new_x is not x

    # RNG inputs are not the same as before
    assert x.owner.inputs[0] is rng
    assert new_x_rng is not rng

    # All other inputs are the same as before, including a, which must be kept equivalent across clones
    for non_rng_inputs, new_non_rng_inputs in zip(x.owner.inputs[1:], new_x_non_rng_inputs):
        assert non_rng_inputs is new_non_rng_inputs

    assert new_c.owner.inputs[0] == new_x
    assert isinstance(new_c.owner.inputs[1], TensorConstant)
    assert new_c.owner.inputs[1].value == 0
