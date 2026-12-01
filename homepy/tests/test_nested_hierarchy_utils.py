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


import itertools

from collections import defaultdict
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from homepy.nested_hierarchy_utils import (
    ROOT_LEVEL,
    NestedHierarchy,
    Node,
    slice_data_by_nested_hierarchies,
    sort_and_nest_hierarchies,
    sort_data,
)
from homepy.tests.utils import fake_dataset, test_dataset


@pytest.mark.parametrize(
    "keys",
    [
        ["group"],
        ["group", "cage"],
        ["group", "ids"],
        ["group", "cage", "ids"],
        ["group", "ids", "cage"],
        ["cage"],
        ["cage", "group"],
        ["cage", "ids"],
        ["cage", "group", "ids"],
        ["cage", "ids", "group"],
        ["ids"],
        ["ids", "cage"],
        ["ids", "group"],
        ["ids", "cage", "group"],
        ["ids", "group", "cage"],
    ],
    ids=str,
)
@pytest.mark.parametrize("return_slices", [False, True])
def test_slice_data_by_nested_hierarchies(keys, return_slices):
    assert len(keys) <= 3, "Test was designed for at most 3 hierarchy levels"

    # Slices only work with dataframe sorted by the key columns
    if return_slices:
        df = sort_data(test_dataset, category_columns=keys, time_columns=[])
    # Shuffle dataset
    else:
        df = test_dataset.sample(frac=1, random_state=71).reset_index(drop=True)

    res_coords, res_tree, res_level_groups = slice_data_by_nested_hierarchies(
        df, keys, return_slices=return_slices
    )

    # Recursive dictionary that can be initialized at any level of depth
    # Taken from https://stackoverflow.com/a/8702435/13311693
    new_tree = lambda: defaultdict(new_tree)

    # Collect expected values, tree and dimension to level groups mapping
    expected_coords = defaultdict(list)
    expected_tree = new_tree()
    expected_level_groups = {}
    df = df.copy()
    df[keys] = df[keys].astype(str)
    for val0 in sorted(df[keys[0]].unique()):
        key_string0 = f"{keys[0]}"
        expected_coords[key_string0].append(val0)
        expected_level_groups[key_string0] = {}
        if len(keys) <= 1:
            leaf_indices = df[df[keys[0]] == val0].index
            expected_tree[key_string0][f"{val0}"] = leaf_indices
            expected_level_groups[f"{val0}"] = {keys[0]: str(val0)}
            continue
        else:
            expected_level_groups[f"{val0}_{keys[1]}"] = {keys[0]: str(val0)}

        for val1 in sorted(df[df[keys[0]] == val0][keys[1]].unique()):
            key_string1 = f"{val0}_{keys[1]}"
            expected_coords[key_string1].append(val1)
            if len(keys) <= 2:
                leaf_indices = df[(df[keys[0]] == val0) & (df[keys[1]] == val1)].index
                expected_tree[key_string0][key_string1][f"{val0}_{val1}"] = leaf_indices
                expected_level_groups[f"{val0}_{val1}"] = {
                    keys[0]: str(val0),
                    keys[1]: str(val1),
                }
                continue
            else:
                expected_level_groups[f"{val0}_{val1}_{keys[2]}"] = {
                    keys[0]: str(val0),
                    keys[1]: str(val1),
                }

            for val2 in sorted(df[(df[keys[0]] == val0) & (df[keys[1]] == val1)][keys[2]].unique()):
                key_string2 = f"{val0}_{val1}_{keys[2]}"
                expected_coords[key_string2].append(val2)
                leaf_indices = df[
                    (df[keys[0]] == val0) & (df[keys[1]] == val1) & (df[keys[2]] == val2)
                ].index
                expected_tree[key_string0][key_string1][key_string2][
                    f"{val0}_{val1}_{val2}"
                ] = leaf_indices
                expected_level_groups[f"{val0}_{val1}_{val2}"] = {
                    keys[0]: str(val0),
                    keys[1]: str(val1),
                    keys[2]: str(val2),
                }

    # Resulting coordinates contain pure lists as values, so they can be compared directly
    assert res_coords == expected_coords

    # Trees must be checked in a nested manner
    res_indices = []
    assert len(res_tree) == len(expected_tree)
    for (res_key, res_value), (expected_key, expected_value) in zip(
        res_tree.items(), expected_tree.items()
    ):
        assert res_key == expected_key
        assert isinstance(res_value, dict), "First item in tree should always be a dictionary"

        assert len(res_value) == len(expected_value)
        for (res_key, res_value), (expected_key, expected_value) in zip(
            res_value.items(), expected_value.items()
        ):
            assert res_key == expected_key
            if not isinstance(res_value, dict):
                if return_slices:
                    assert isinstance(res_value, slice)
                    res_value = df[res_value].index
                pd.testing.assert_index_equal(res_value, expected_value, check_order=False)
                res_indices = np.hstack((res_indices, res_value))
                continue

            assert len(res_value) == len(expected_value)
            for (res_key, res_value), (expected_key, expected_value) in zip(
                res_value.items(), expected_value.items()
            ):
                assert res_key == expected_key
                if not isinstance(res_value, dict):
                    if return_slices:
                        assert isinstance(res_value, slice)
                        res_value = df[res_value].index
                    pd.testing.assert_index_equal(res_value, expected_value, check_order=False)
                    res_indices = np.hstack((res_indices, res_value))
                    continue

                assert len(res_value) == len(expected_value)
                for (res_key, res_value), (expected_key, expected_value) in zip(
                    res_value.items(), expected_value.items()
                ):
                    if return_slices:
                        assert isinstance(res_value, slice)
                        res_value = df[res_value].index
                    assert res_key == expected_key
                    assert not isinstance(res_value, dict), "Too many depth levels"
                    pd.testing.assert_index_equal(res_value, expected_value, check_order=False)
                    res_indices = np.hstack((res_indices, res_value))

    # Assert expected level groups are equal
    assert res_level_groups == expected_level_groups

    # Check all indexes from original dataset are included in the output leaf values
    pd.testing.assert_index_equal(
        test_dataset.index,
        pd.Index(res_indices.astype(int)),
        check_order=False,
    )


@pytest.mark.parametrize("return_slices", [False, True])
def test_slice_data_by_nested_hierarchies_no_hierarchies(return_slices):
    # Slices only work with a sorted dataframe
    if return_slices:
        df = test_dataset
    # Shuffle dataset
    else:
        df = test_dataset.sample(frac=1, random_state=175).reset_index(drop=True)

    res_coords, res_tree, res_level_groups = slice_data_by_nested_hierarchies(
        df, [], return_slices=return_slices
    )

    assert res_coords == {}
    values = res_tree.pop(None)
    assert res_tree == {}
    assert res_level_groups == {}

    if return_slices:
        assert isinstance(values, slice)
        values = df[values].index
    pd.testing.assert_index_equal(test_dataset.index, values, check_order=False)


@pytest.mark.parametrize("keys", [[], ["ids"]])
def test_slice_data_by_nested_hierarchies_slices_unsorted_raises(keys):
    # Shuffle dataset
    df = test_dataset.sample(frac=1, random_state=173)
    with pytest.raises(
        ValueError,
        match="Hierarchical indexes are not sorted, cannot return slices",
    ):
        slice_data_by_nested_hierarchies(df, keys, return_slices=True)


@pytest.mark.parametrize(
    "keys",
    [
        [],
        ["group"],
        ["group", "cage"],
        ["group", "ids"],
        ["group", "cage", "ids"],
        ["group", "ids", "cage"],
        ["cage"],
        ["cage", "group"],
        ["cage", "ids"],
        ["cage", "group", "ids"],
        ["cage", "ids", "group"],
        ["ids"],
        ["ids", "cage"],
        ["ids", "group"],
        ["ids", "cage", "group"],
        ["ids", "group", "cage"],
    ],
    ids=str,
)
def test_sort_and_nest_hierarchies(keys):
    sorted_keys = sort_and_nest_hierarchies(keys, test_dataset)
    assert sorted_keys == list(sorted(keys, key=lambda k: {"group": 1, "cage": 2, "ids": 3}[k]))


def test_sort_and_nest_hierarchies_nested():
    keys = ["ids", ["cage", "group"]]
    sorted_keys = sort_and_nest_hierarchies(keys, test_dataset)
    assert sorted_keys == ["group", "cage", "ids"]


def test_sort_and_nest_hierarchies_too_many_levels_raises():
    keys = [["ids", ["cage", "group"]]]
    with pytest.raises(ValueError, match="Only one level of nesting allowed"):
        sort_and_nest_hierarchies(keys, test_dataset)


def test_sort_and_nest_hierarchies_with_weeks():
    category_columns = ["week", "group", "gender", "cage", "ids"]
    expected_order1 = {
        "gender": 0,
        "group": 1,
        "week": 2,
        "cage": 3,
        "ids": 4,
    }
    output = sort_and_nest_hierarchies(["week", "group", "gender", "cage", "ids"], fake_dataset)
    assert output == sorted(category_columns, key=lambda x: expected_order1[x])
    subset_data = fake_dataset.query("week < 2")
    expected_order2 = {
        "gender": 0,
        "week": 1,
        "group": 2,
        "cage": 3,
        "ids": 4,
    }
    output = sort_and_nest_hierarchies(["week", "group", "gender", "cage", "ids"], subset_data)
    assert output == sorted(category_columns, key=lambda x: expected_order2[x])


@pytest.fixture(scope="module", params=[True, False])
def return_slices(request):
    return request.param


@pytest.fixture(scope="module", params=["group_cage_ids", "cage_group_ids"])
def category_columns(request):
    return request.param.split("_")


@pytest.fixture(scope="module")
def dataset_hierarchy(return_slices, category_columns):
    if return_slices:
        dataset = sort_data(
            fake_dataset, category_columns=category_columns, time_columns=["week", "bins"]
        )
    else:
        dataset = fake_dataset.sample(frac=1).reset_index(drop=True)
    hierarchy = NestedHierarchy(dataset, nested_hierarchies=category_columns)
    return dataset, hierarchy, category_columns


@pytest.mark.parametrize(
    "depth, selected",
    [
        (None, None),
        (1, None),
        (2, None),
        (None, {"group": "A"}),
        (None, {"cage": 1}),
        (2, {"group": "A", "cage": 0}),
        (2, {"group": "A", "cage": 1}),
        (3, {"group": "A", "cage": 0}),
        (4, {"group": "A", "cage": 0, "ids": 1}),
    ],
    ids=itertools.count(),
)
def test_query_dim_names_and_observations(dataset_hierarchy, depth, selected):
    dataset, hierarchy, nested_hierarchies = dataset_hierarchy
    level = None
    _depth = depth if depth is not None else 1
    level = hierarchy.depth_to_level[_depth]
    if selected is not None:
        to_query = {k: v for k, v in selected.items()}
        dataset = dataset.query(" and ".join([f"{k} == {v!r}" for k, v in to_query.items()]))
    if _depth == 0:
        expected_dimension_names = [ROOT_LEVEL]
        expected_observation_indexes = [dataset.index]
    elif _depth == 1:
        expected_dimension_names = [nested_hierarchies[0]]
        expected_observation_indexes = [dataset.index]
    else:
        groups = dataset.groupby(nested_hierarchies[: _depth - 1]).groups
        if len(groups) > 0:
            dim_names, expected_observation_indexes = zip(*(groups.items()))
            if len(nested_hierarchies[: _depth - 1]) == 1:
                dim_names = [[d] for d in dim_names]
            expected_dimension_names = ["_".join([f"{n}" for n in values]) for values in dim_names]
            if len(nested_hierarchies) > _depth - 1:
                expected_dimension_names = [
                    dim_name + f"_{nested_hierarchies[_depth - 1]}"
                    for dim_name in expected_dimension_names
                ]
        else:
            expected_dimension_names = []
            expected_observation_indexes = []
    expected = dict(zip(expected_dimension_names, expected_observation_indexes))

    def normalize_indexes(index):
        if isinstance(index, slice):
            return np.arange(index.start, index.stop, index.step, dtype="int64")
        else:
            return np.sort(index)

    results = hierarchy.query_dim_names_and_observations(
        selected=selected,
        depth=depth,
        level=None,
    )

    assert set(expected) == set(results)
    if len(expected) > 0:
        assert all(
            np.allclose(normalize_indexes(obs_index), normalize_indexes(expected[dim_name]))
            for dim_name, obs_index in results.items()
        )

    results = hierarchy.query_dim_names_and_observations(
        selected=selected,
        depth=None,
        level=level,
    )

    assert set(expected) == set(results)
    if len(expected) > 0:
        assert all(
            np.allclose(normalize_indexes(obs_index), normalize_indexes(expected[dim_name]))
            for dim_name, obs_index in results.items()
        )
    if _depth - 1 == len(nested_hierarchies):
        results = hierarchy.query_dim_names_and_observations(
            selected=selected,
            depth=None,
            level="all",
        )
        assert set(expected) == set(results)
        if len(expected) > 0:
            assert all(
                np.allclose(normalize_indexes(obs_index), normalize_indexes(expected[dim_name]))
                for dim_name, obs_index in results.items()
            )


@pytest.mark.parametrize(
    "keys",
    [
        [],
        ["group"],
        ["group", "cage"],
        ["group", "ids"],
        ["group", "cage", "ids"],
        ["group", "ids", "cage"],
        ["cage"],
        ["cage", "group"],
        ["cage", "ids"],
        ["cage", "group", "ids"],
        ["cage", "ids", "group"],
        ["ids"],
        ["ids", "cage"],
        ["ids", "group"],
        ["ids", "cage", "group"],
        ["ids", "group", "cage"],
    ],
    ids=str,
)
@pytest.mark.parametrize("return_slices", [False, True])
def test_NestedHierarchy(keys, return_slices):
    assert len(keys) <= 3, "Test was designed for at most 3 hierarchy levels"

    # Slices only work with dataframe sorted by the key columns
    if return_slices:
        df = sort_data(test_dataset, category_columns=keys, time_columns=[])
    # Shuffle dataset
    else:
        df = test_dataset.sample(frac=1, random_state=71).reset_index(drop=True)

    hierarchy = NestedHierarchy(data=df, nested_hierarchies=keys)
    assert hierarchy.depth == len(keys) + 1
    assert hierarchy.nodes[(ROOT_LEVEL, ROOT_LEVEL, ROOT_LEVEL)] is hierarchy.tree

    assert len(hierarchy.levels[ROOT_LEVEL]) == 1
    assert len(hierarchy.levels[None]) == 1
    for depth, level in enumerate([ROOT_LEVEL, None] + keys):
        assert hierarchy.level_depth[level] == depth
        assert hierarchy.depth_to_level[depth] == level
    assert hierarchy.dim_to_level[ROOT_LEVEL] == ROOT_LEVEL
    if return_slices:
        assert hierarchy.levels[ROOT_LEVEL][0].observation_indexes == slice(0, len(df))
        assert hierarchy.levels[None][0].observation_indexes == slice(0, len(df))
    else:
        obs_indexes = hierarchy.levels[ROOT_LEVEL][0].observation_indexes
        if isinstance(obs_indexes, slice):
            obs_indexes = np.arange(obs_indexes.start, obs_indexes.stop)
        assert np.all(np.sort(obs_indexes) == np.arange(len(df)))
        obs_indexes = hierarchy.levels[None][0].observation_indexes
        if isinstance(obs_indexes, slice):
            obs_indexes = np.arange(obs_indexes.start, obs_indexes.stop)
        assert np.all(np.sort(obs_indexes) == np.arange(len(df)))

    if len(keys) == 0:
        assert hierarchy.nodes[Node(None, None, ROOT_LEVEL)] is hierarchy.tree[None]
    else:
        df = df.copy()
        df[keys] = df[keys].astype(str)
        for val0 in sorted(df[keys[0]].unique()):
            key_string0 = f"{keys[0]}"
            layer = hierarchy.levels[key_string0]
            dim_name0 = dim_name = f"{val0}" if len(keys) <= 1 else f"{val0}_{keys[1]}"
            matched_nodes = [details for details in layer if details.node.dim_name == dim_name]
            assert len(matched_nodes) == 1
            matched_node = matched_nodes[0]
            assert matched_node.node.parent_dim == key_string0
            assert matched_node.node.level == keys[0]
            assert matched_node.node == Node(keys[0], dim_name, key_string0)
            assert hierarchy.nodes[matched_node.node] is hierarchy.tree[key_string0][dim_name0]
            assert matched_node.is_leaf == (len(keys) <= 1)
            assert hierarchy.dim_to_level[dim_name] == f"{keys[0]}"
            assert hierarchy.depth_to_level[1] == None
            if matched_node.is_leaf:
                assert matched_node.n_children == 0
            else:
                assert matched_node.n_children == len(df[df[keys[0]] == val0][keys[1]].unique())
            observed_index = df[df[keys[0]] == val0].index
            if return_slices:
                assert matched_node.observation_indexes == slice(
                    observed_index.min(), observed_index.max() + 1
                )
            else:
                obs_indexes = matched_node.observation_indexes
                if isinstance(obs_indexes, slice):
                    obs_indexes = np.arange(obs_indexes.start, obs_indexes.stop)
                assert np.all(np.sort(obs_indexes) == np.sort(observed_index))
            if len(keys) <= 1:
                continue

            for val1 in sorted(df[df[keys[0]] == val0][keys[1]].unique()):
                key_string1 = f"{val0}_{keys[1]}"
                layer = hierarchy.levels[f"{keys[1]}"]
                dim_name1 = dim_name = (
                    f"{val0}_{val1}" if len(keys) <= 2 else f"{val0}_{val1}_{keys[2]}"
                )
                matched_nodes = [details for details in layer if details.node.dim_name == dim_name]
                assert len(matched_nodes) == 1
                matched_node = matched_nodes[0]
                assert matched_node.node.parent_dim == key_string1
                assert matched_node.node.level == keys[1]
                assert matched_node.node == Node(keys[1], dim_name, key_string1)
                assert (
                    hierarchy.nodes[matched_node.node]
                    is hierarchy.tree[key_string0][dim_name0][dim_name1]
                )
                assert matched_node.is_leaf == (len(keys) <= 2)
                assert hierarchy.dim_to_level[dim_name] == f"{keys[1]}"
                if matched_node.is_leaf:
                    assert matched_node.n_children == 0
                else:
                    assert matched_node.n_children == len(
                        df[(df[keys[0]] == val0) & (df[keys[1]] == val1)][keys[2]].unique()
                    )
                observed_index = df[(df[keys[0]] == val0) & (df[keys[1]] == val1)].index
                if return_slices:
                    assert matched_node.observation_indexes == slice(
                        observed_index.min(), observed_index.max() + 1
                    )
                else:
                    obs_indexes = matched_node.observation_indexes
                    if isinstance(obs_indexes, slice):
                        obs_indexes = np.arange(obs_indexes.start, obs_indexes.stop)
                    assert np.all(np.sort(obs_indexes) == np.sort(observed_index))
                if len(keys) <= 2:
                    continue

                for val2 in sorted(
                    df[(df[keys[0]] == val0) & (df[keys[1]] == val1)][keys[2]].unique()
                ):
                    key_string2 = f"{val0}_{val1}_{keys[2]}"
                    layer = hierarchy.levels[f"{keys[2]}"]
                    dim_name2 = dim_name = (
                        f"{val0}_{val1}_{val2}"
                        if len(keys) <= 3
                        else f"{val0}_{val1}_{val2}_{keys[3]}"
                    )
                    matched_nodes = [
                        details for details in layer if details.node.dim_name == dim_name
                    ]
                    assert len(matched_nodes) == 1
                    matched_node = matched_nodes[0]
                    assert matched_node.node.level == keys[2]
                    assert matched_node.node.parent_dim == key_string2
                    assert hierarchy.dim_to_level[dim_name] == f"{keys[2]}"
                    assert matched_node.node == Node(keys[2], dim_name, key_string2)
                    assert (
                        hierarchy.nodes[matched_node.node]
                        is hierarchy.tree[key_string0][dim_name0][dim_name1][dim_name2]
                    )
                    assert matched_node.is_leaf == (len(keys) <= 3)
                    assert matched_node.n_children == 0
                    observed_index = df[
                        (df[keys[0]] == val0) & (df[keys[1]] == val1) & (df[keys[2]] == val2)
                    ].index
                    if return_slices:
                        assert matched_node.observation_indexes == slice(
                            observed_index.min(), observed_index.max() + 1
                        )
                    else:
                        obs_indexes = matched_node.observation_indexes
                        if isinstance(obs_indexes, slice):
                            obs_indexes = np.arange(obs_indexes.start, obs_indexes.stop)
                        assert np.all(np.sort(obs_indexes) == np.sort(observed_index))
                    if len(keys) <= 3:
                        continue


@pytest.fixture(scope="module")
def mock_hierarchy_dataset():
    return (
        pd.MultiIndex.from_product(
            [["a", "b", "c"], ["a", "b", "c"], ["a", "b", "c"], range(10)],
            names=["level0", "level1", "level2", "observation"],
        )
        .to_frame()
        .reset_index(drop=True)
    )


@pytest.fixture(scope="module")
def mock_hierarchy(mock_hierarchy_dataset):
    return NestedHierarchy(
        mock_hierarchy_dataset, nested_hierarchies=["level0", "level1", "level2"]
    )


@pytest.mark.parametrize(
    "cutoff",
    [
        (None, None),
        (3, None),
        (None, "level1"),
    ],
)
def test_NestedHierarchy_walk_hierarchy(cutoff, mock_hierarchy):
    depth_cutoff, level_cutoff = cutoff
    hierarchy = mock_hierarchy

    def root_side_effect(**kwargs):
        return (ROOT_LEVEL, ROOT_LEVEL)

    def side_effect(*args, **kwargs):
        return (kwargs.get("dim_name"), kwargs.get("level"))

    root_callback = Mock(side_effect=root_side_effect)
    intermediate_callback = Mock(side_effect=side_effect)
    leaf_callback = Mock(side_effect=side_effect)
    root_kwargs = {"extra": "value"}
    intermediate_kwargs = {"extra": "value"}
    leaf_kwargs = {"extra": "value"}
    outputs = hierarchy.walk_hierarchy(
        root_callback=root_callback,
        intermediate_callback=intermediate_callback,
        leaf_callback=leaf_callback,
        root_kwargs=root_kwargs,
        intermediate_kwargs=intermediate_kwargs,
        leaf_kwargs=leaf_kwargs,
        depth_cutoff=depth_cutoff,
        level_cutoff=level_cutoff,
    )
    if depth_cutoff is None and level_cutoff is None:
        reached_depth = hierarchy.depth
    elif depth_cutoff is not None:
        reached_depth = depth_cutoff
    else:
        reached_depth = hierarchy.level_depth[level_cutoff]
    assert outputs == [
        (details.node.dim_name, details.node.level)
        for details in hierarchy.levels[hierarchy.depth_to_level[reached_depth]]
    ]
    intermediate_call_count = 0
    leaf_call_count = 0
    prev_level = ROOT_LEVEL
    for level_depth, (level, details) in enumerate(hierarchy.levels.items()):
        if level_depth > reached_depth:
            continue
        if level is ROOT_LEVEL:
            root_callback.assert_called_once_with(
                subtree=hierarchy.tree,
                level=ROOT_LEVEL,
                hierarchy=hierarchy,
                **root_kwargs,
            )
        else:
            for detail in details:
                node = detail.node
                if not detail.is_leaf:
                    positional, keyword = intermediate_callback.call_args_list[
                        intermediate_call_count
                    ]
                    assert positional == ((node.parent_dim, prev_level),)
                    assert keyword == dict(
                        depth=detail.depth,
                        ind=detail.ind,
                        dim_name=node.dim_name,
                        level=node.level,
                        subtree=hierarchy.nodes[node],
                        hierarchy=hierarchy,
                        **intermediate_kwargs,
                    )
                    intermediate_call_count += 1
                else:
                    positional, keyword = leaf_callback.call_args_list[leaf_call_count]
                    assert positional == ((node.parent_dim, prev_level),)
                    assert keyword == dict(
                        depth=detail.depth,
                        ind=detail.ind,
                        dim_name=node.dim_name,
                        level=node.level,
                        subtree=hierarchy.nodes[node],
                        hierarchy=hierarchy,
                        **leaf_kwargs,
                    )
                    leaf_call_count += 1
        prev_level = level
    assert len(intermediate_callback.call_args_list) == intermediate_call_count
    assert len(leaf_callback.call_args_list) == leaf_call_count


def test_NestedHierarchy_walk_hierarchy_wrong_cutoff(mock_hierarchy):
    with pytest.raises(
        ValueError, match="Only one of 'level_cutoff' or 'depth_cutoff' can be specified at a time"
    ):
        mock_hierarchy.walk_hierarchy(level_cutoff="level1", depth_cutoff=2)


def test_NestedHierarchy_walk_hierarchy_starting_node(mock_hierarchy):
    root_level = None

    def root_callback(level, **kwargs):
        nonlocal root_level
        root_level = level
        return

    def leaf_callback(parent_value, depth, **kwargs):
        return depth

    test_nodes = [(details[0].node, details[0].depth) for details in mock_hierarchy.levels.values()]
    for starting_node, starting_depth in test_nodes:
        leaf_depths = mock_hierarchy.walk_hierarchy(
            starting_node=starting_node, root_callback=root_callback, leaf_callback=leaf_callback
        )
        assert root_level is starting_node.level
        assert all([depth + starting_depth == mock_hierarchy.depth for depth in leaf_depths])
