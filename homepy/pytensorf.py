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

from typing import List, Union

import numpy as np
import pytensor
import pytensor.tensor as pt
from pymc.logprob.utils import get_underlying_scalar_constant_value
from pymc.pytensorf import find_rng_nodes
from pytensor.graph import FunctionGraph
from pytensor.graph.basic import clone_get_equiv
from pytensor.tensor.exceptions import NotScalarConstantError
from pytensor.tensor.random.basic import NormalRV

try:
    # Support PyTensor versions >= 2.8.0
    from pytensor.graph.rewriting.basic import in2out, node_rewriter
except ImportError:
    from pytensor.graph.opt import in2out
    from pytensor.graph.opt import local_optimizer as node_rewriter


def resampled_as_non_centered(outputs, resampled_vars, free_RVs):
    # We make a shallow copy of the lists so that we don't make alter the original ones
    resampled_vars = [[rv for rv in rvs] for rvs in resampled_vars]
    resampled_vars_mapping = {
        rv.name: (i, j)
        for i, rvs in enumerate(resampled_vars)
        for j, rv in enumerate(rvs)
    }
    free_RV_names = [rv.name for rv in free_RVs]

    @node_rewriter([NormalRV])
    def make_normal_not_centered(fgraph, node):
        nonlocal resampled_vars
        nonlocal free_RVs
        nonlocal free_RV_names
        rng, size, loc, scale = node.inputs

        try:
            loc_is_zero = get_underlying_scalar_constant_value(loc) == 0
        except NotScalarConstantError:
            loc_is_zero = False

        name = getattr(node.outputs[1], "name", None)
        if not loc_is_zero and name in resampled_vars_mapping:
            raw = pt.random.normal(0, 1, rng=rng, size=size)
            raw.name = name + "_raw"
            og_index = resampled_vars_mapping[name]
            resampled_vars[og_index[0]][og_index[1]] = raw
            if name in free_RV_names:
                free_RVs[free_RV_names.index(name)] = raw
                free_RV_names[free_RV_names.index(name)] = raw.name
            elif raw not in free_RVs:
                free_RVs.append(raw)
                free_RV_names.append(raw.name)
            new_node = scale * raw + loc
            new_node.name = name
            # Do not try to replace the first output (next_rng state)
            return [None, new_node]

    rewrite = in2out(make_normal_not_centered)
    graph = FunctionGraph(outputs=outputs, clone=False)
    rewrite.apply(graph)
    return graph.outputs, free_RVs, resampled_vars


def clone_replace_rv_consistent(outputs, free_RVs, replace):
    # Due to https://github.com/aesara-devs/aesara/issues/1156 (historical Aesara issue)
    # We need to manually replace the input RVs in the cloned graph
    # using a clone_get_equiv
    # Keep ownerless inputs (shared data, dim lengths, rng states) un-cloned so
    # that PyMC's identity-based constant_data volatility checks keep working.
    # The rng states are explicitly replaced with fresh generators below.
    clone_map = clone_get_equiv(
        [],
        outputs,
        copy_inputs=False,
        copy_orphans=False,
    )
    fg = FunctionGraph(None, [clone_map[o] for o in outputs], clone=False)
    # We need to clone the random streams so that the cloned RVs use different generators
    # That way, the draws across the cloned and uncloned graph will be uncorrelated
    rng_nodes = find_rng_nodes(fg.outputs)
    new_rng_nodes: List[Union[np.random.RandomState, np.random.Generator]] = []

    for _ in rng_nodes:
        new_rng_nodes.append(pytensor.shared(np.random.Generator(np.random.PCG64())))
    orig_replace = {clone_map[rv]: rv for rv in free_RVs if rv in clone_map}
    orig_replace.update(dict(zip(rng_nodes, new_rng_nodes)))
    # replace_var can only be constant values or shared, not graph that depend on nodes
    # of the previous model
    orig_replace.update(
        {
            clone_map[var]: replace_value
            for var, replace_value in replace.items()
            if var in clone_map
        }
    )
    fg.replace_all(
        [(k, v) for k, v in orig_replace.items()],
        import_missing=True,
    )
    return fg.outputs
