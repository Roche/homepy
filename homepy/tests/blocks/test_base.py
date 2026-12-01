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


from collections import defaultdict
from re import escape

import numpy as np
import pytest

from pytensor import tensor as pt
from homepy.blocks import MethodNotImplementedError, ModelBlock, SortNestedHierarchies
from homepy.models import Model
from homepy.nested_hierarchy_utils import sort_data
from homepy.tests.utils import fake_dataset


def test_base_model_block():
    block = ModelBlock()

    with pytest.raises(KeyError):
        block.read_config()

    with pytest.raises(MethodNotImplementedError):
        block.preprocess_data()

    with pytest.raises(MethodNotImplementedError):
        block.make_latent_rvs()

    with pytest.raises(MethodNotImplementedError):
        block.make_observations([])

    x = pt.scalar("x")
    y = pt.vector("y")
    reduced_inputs = block.sum_reduce_inputs([x, y])
    assert reduced_inputs.ndim == 1
    assert np.all(reduced_inputs.eval({x: 1, y: [0, 1, 2]}) == [1, 2, 3])


@pytest.mark.parametrize("test_method", ("summaries", "plots"))
def test_base_model_make_summaries_plots(test_method):
    class TestModelBlock(ModelBlock):
        def __init__(self, *args, **kwargs):
            self.methods_called = defaultdict(int)
            super().__init__(*args, **kwargs)

        def summary_one(self, arg, **kwargs):
            self.methods_called["one"] += 1
            return arg, kwargs

        def summary_two(self, arg, **kwargs):
            self.methods_called["two"] += 1
            return arg, kwargs

        def summary_three(self, arg, **kwargs):
            self.methods_called["three"] += 1
            return None

        def plot_one(self, arg, **kwargs):
            self.methods_called["one"] += 1
            return arg, kwargs

        def plot_two(self, arg, **kwargs):
            self.methods_called["two"] += 1
            return arg, kwargs

        def plot_three(self, arg, **kwargs):
            self.methods_called["three"] += 1
            return None

    block = TestModelBlock()

    config = {
        "one": {"kwarg": "a"},
        "two": {"kwarg1": "b1", "kwarg2": "b2"},
        "three": {"kwarg": "c"},
    }

    block_method = block.make_summaries if test_method == "summaries" else block.make_plots

    ret = block_method("idata", config=config)
    assert block.methods_called["one"] == 1
    assert block.methods_called["two"] == 1
    assert block.methods_called["three"] == 1
    assert ret["one"] == ("idata", config["one"])
    assert ret["two"] == ("idata", config["two"])
    assert "three" not in ret

    selected_kwarg = "selected_summaries" if test_method == "summaries" else "selected_plots"
    ret = block_method("idata", config=config, **{selected_kwarg: ("one",)})
    assert block.methods_called["one"] == 2
    assert block.methods_called["two"] == 1
    assert block.methods_called["three"] == 1
    assert ret["one"] == ("idata", config["one"])

    selected_method = "summary_two" if test_method == "summaries" else "plot_two"
    ret = block_method("idata", config=config, **{selected_kwarg: (selected_method,)})
    assert block.methods_called["one"] == 2
    assert block.methods_called["two"] == 2
    assert block.methods_called["three"] == 1
    assert ret["two"] == ("idata", config["two"])


@pytest.mark.parametrize(
    "config, expected_nested_hierarchies, expected_time_columns",
    [
        # Default values
        (
            None,
            [],
            ["week", "bins"],
        ),
        # Explicit hierarchy
        (
            dict(
                hierarchies=dict(
                    nested_hierarchies=["group", "ids"],
                    time_columns=["week"],
                ),
                another_block=dict(
                    nested_hierarchies=["ids", "cage", "group"]
                ),  # Should be ignored
            ),
            ["group", "ids"],
            ["week"],
        ),
        # Hierachies defined in another block
        (
            dict(
                hierarchies=dict(
                    time_columns=["week"],
                ),
                another_block=dict(nested_hierarchies=["cage", "ids"]),
            ),
            ["cage", "ids"],
            ["week"],
        ),
    ],
)
def test_sort_nested_hierarchies_block(config, expected_nested_hierarchies, expected_time_columns):
    # Shuffle dataset
    data = fake_dataset.sample(frac=1).reset_index(drop=True)

    model = Model(
        blocks_config=dict(hierarchies=SortNestedHierarchies),
        data=data,
        config=config,
    )

    (block,) = model.blocks
    assert block.nested_hierarchies == expected_nested_hierarchies
    assert block.time_columns == expected_time_columns

    assert model.data is data
    assert model.preprocessed_data is not data

    sorted_feature = sort_data(data, expected_nested_hierarchies, expected_time_columns)["featureA"]
    assert not np.all(np.equal(model.data["featureA"], sorted_feature))


def test_sort_nested_hierarchies_block_deprecated_key():
    # Shuffle dataset
    data = fake_dataset.sample(frac=1).reset_index(drop=True)

    hierarchies_dict = dict(
        nested_hierarchy=["group", "ids", "cage"],
        time_columns=["week"],
    )

    with pytest.warns(UserWarning, match=escape("The key `nested_hierarchy` is deprecated")):
        model = Model(
            blocks_config=dict(hierarchies=SortNestedHierarchies),
            data=data,
            config=dict(hierarchies=hierarchies_dict),
        )

    sorted_feature = sort_data(
        data, hierarchies_dict["nested_hierarchy"], hierarchies_dict["time_columns"]
    )["featureA"]
    assert not np.all(np.equal(model.data["featureA"], sorted_feature))
