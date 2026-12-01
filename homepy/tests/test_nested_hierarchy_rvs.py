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
from random import choice

import numpy as np
import pymc as pm
import pytest

from pytensor.tensor.variable import TensorVariable
from homepy.nested_hierarchy_rvs import (
    make_hierarchical_coefs,
    make_hierarchical_weights,
)
from homepy.nested_hierarchy_utils import ROOT_LEVEL, NestedHierarchy
from homepy.tests.utils import test_dataset, test_dataset_symmetric


def assert_distribution_class(var, dist_class):
    assert isinstance(var.owner.op, dist_class)


class TestMakeHierarchicalWeights:
    @classmethod
    def setup_class(cls):
        nesting_levels = ["group", "cage", "ids"]

        cls.hierarchy = NestedHierarchy(
            test_dataset_symmetric,
            nesting_levels,
        )
        cls.coords = cls.hierarchy.coords.copy()
        cls.coords["behavior"] = ("sleeping", "eating")

    @pytest.mark.parametrize(
        "nesting_levels",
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
    def test_basic(self, nesting_levels):

        hierarchy = NestedHierarchy(
            test_dataset,
            nesting_levels,
        )
        coords = hierarchy.coords.copy()
        coords["behavior"] = ("sleeping", "eating")

        level_kwargs = {i + 1: {"pooling": "none"} for i in range(len(nesting_levels))}

        with pm.Model(coords=coords) as model:
            scales, rvs_in_level = make_hierarchical_weights(
                hierarchy=hierarchy,
                name_prefix="prefix",
                coef_dims="behavior",
                level_kwargs=level_kwargs,
            )

        # Check how many scales we expect to be learnable or not
        nested_children_counter = defaultdict(set)
        nested_depth_counter = defaultdict(set)
        level_to_depth = {}
        if nesting_levels:
            for group in test_dataset.groupby(nesting_levels).groups:
                name_prev = ""
                if not isinstance(group, tuple):
                    group = (group,)
                for depth, (level, item) in enumerate(zip(nesting_levels, group)):
                    name_level = f"{name_prev}_{level}" if name_prev else f"{level}"
                    depth_item = f"{name_prev}_{item}" if name_prev else f"{item}"
                    nested_children_counter[name_level].add(item)
                    nested_depth_counter[depth].add(depth_item)
                    level_to_depth[name_level] = depth
                    name_prev = f"{name_prev}_{item}" if name_prev else f"{item}"

        assert scales.keys() == nested_children_counter.keys()
        expected_rvs_per_level = {}
        for scale_key, children in nested_children_counter.items():
            level_key = nesting_levels[level_to_depth[scale_key]]
            if level_key not in expected_rvs_per_level:
                expected_rvs_per_level[level_key] = []
            n_children = len(nested_depth_counter[level_to_depth[scale_key]])
            if n_children <= 2:
                assert scales[scale_key] == np.array(1.0)
            else:
                assert scales[scale_key] in model.unobserved_RVs
                assert_distribution_class(scales[scale_key], pm.HalfNormal)
                assert scales[scale_key].name == f"prefix_coefs_{scale_key}_weight"
                expected_rvs_per_level[level_key].append(f"prefix_coefs_{scale_key}_weight")
        assert set(rvs_in_level) == set(expected_rvs_per_level)
        assert set(rvs_in_level) <= set(nesting_levels)
        for level_key, expected_rv_names in expected_rvs_per_level.items():
            assert set(expected_rv_names) == {rv.name for _, rv in rvs_in_level[level_key]}

    @pytest.mark.parametrize(
        "nesting_levels",
        [
            ["group", "cage", "ids"],
            ["cage", "group", "ids"],
        ],
        ids=str,
    )
    @pytest.mark.parametrize("learnable0", [True, False])
    @pytest.mark.parametrize("learnable1", [True, False])
    @pytest.mark.parametrize("learnable2", [True, False])
    @pytest.mark.parametrize(
        "pooling0",
        [
            "none",
        ],
    )
    @pytest.mark.parametrize("pooling1", ["complete", "none", "partial"])
    @pytest.mark.parametrize("pooling2", ["complete", "none", "partial"])
    def test_learnable_pooling(
        self,
        nesting_levels,
        learnable0,
        learnable1,
        learnable2,
        pooling0,
        pooling1,
        pooling2,
    ):
        hierarchy = NestedHierarchy(
            test_dataset_symmetric,
            nesting_levels,
        )

        learnable_levels = (learnable0, learnable1, learnable2)
        pooling_levels = (pooling0, pooling1, pooling2)
        level_kwargs = {
            i: dict(learnable=learnable, pooling=pooling)
            for i, (learnable, pooling) in enumerate(zip(learnable_levels, pooling_levels), start=1)
        }

        with pm.Model(coords=hierarchy.coords) as model:
            _, rvs_in_level = make_hierarchical_weights(
                hierarchy=hierarchy,
                level_kwargs=level_kwargs,
            )

        # Compute expected number of model variables
        dims = [
            1,
            test_dataset_symmetric[nesting_levels[0]].nunique(),
            test_dataset_symmetric[nesting_levels[1]].nunique(),
        ]
        dims = dims[: len(nesting_levels)]

        dims = np.cumprod(dims)
        relevant_dims = [
            dim if pooling == "none" else (dim + 1 if pooling == "partial" else 1)
            for dim, learnable, pooling in zip(dims, learnable_levels, pooling_levels)
            if learnable
        ]
        expected_rvs = np.sum(relevant_dims)
        assert len(model.free_RVs) == expected_rvs
        expected_rvs_0 = (
            0
            if not learnable0 or pooling0 == "complete"
            else len(hierarchy.levels[hierarchy.depth_to_level[1]])
        )
        expected_rvs_1 = (
            0
            if not learnable1 or pooling1 == "complete"
            else len(hierarchy.levels[hierarchy.depth_to_level[2]])
        )
        expected_rvs_2 = (
            0
            if not learnable2 or pooling2 == "complete"
            else len(hierarchy.levels[hierarchy.depth_to_level[3]])
        )
        expected = [expected_rvs_0, expected_rvs_1, expected_rvs_2]
        assert [len(rvs) for rvs in rvs_in_level.values()] == expected

    def test_custom_level(self):
        level_kwargs = {
            1: {"learnable": False, "value": 9},
            2: {
                "learnable": True,
                "pooling": "partial",
                "distribution": "Exponential",
                "prior_kwargs": {"lam": 2},
            },
            3: {"learnable": True, "pooling": "complete"},
        }

        with pm.Model(coords=self.coords) as model:
            scales, rvs_in_level = make_hierarchical_weights(
                hierarchy=self.hierarchy,
                level_kwargs=level_kwargs,
                name_prefix="prefix_",
            )

        assert scales["group"] == 9

        # Check for correct partial pooling
        assert_distribution_class(model["prefix_weight_cage"], pm.Exponential)
        assert scales["HD_cage"] in model.unobserved_RVs
        assert_distribution_class(model["prefix_coefs_HD_cage_weight_raw"], pm.Exponential)
        assert scales["WT_cage"] in model.unobserved_RVs
        assert_distribution_class(model["prefix_coefs_WT_cage_weight_raw"], pm.Exponential)

        # Check for correct complete pooling
        assert scales["HD_1_ids"] in model.unobserved_RVs
        assert scales["HD_2_ids"] is scales["HD_1_ids"]
        assert_distribution_class(model["prefix_weight_ids"], pm.HalfNormal)
        assert len(rvs_in_level["group"]) == 0
        assert len(rvs_in_level["cage"]) == 2
        assert len(rvs_in_level["ids"]) == 0

    def test_invalid_pooling(self):

        level_kwargs = {
            2: {"learnable": True, "pooling": "diagonal"},
        }

        with pm.Model(coords=self.coords) as model:
            with pytest.raises(
                ValueError,
                match="Pooling type not understood: diagonal. ",
            ):
                make_hierarchical_weights(
                    hierarchy=self.hierarchy,
                    level_kwargs=level_kwargs,
                )

    def test_no_level_kwargs(self):
        with pm.Model(coords=self.coords) as model:
            make_hierarchical_weights(
                hierarchy=self.hierarchy,
                level_kwargs=None,
                name_prefix="prefix_",
            )

        assert len(model.free_RVs) == 2

    def test_level_kwargs_key_type_check(self):
        with pm.Model():
            with pytest.raises(TypeError, match="All keys of level_kwargs must be integers"):
                make_hierarchical_weights(
                    hierarchy=self.hierarchy,
                    level_kwargs={
                        "0": {"kernel": "ExpQuad(1, 1)"},
                        "1": {"kernel": "ExpQuad(1, 1)"},
                    },
                )


class TestMakeHierarchicalCoefs:
    @classmethod
    def setup_class(cls):
        cls.nesting_levels = ["group", "cage", "ids"]

        cls.level_scale_kwargs = {
            1: {"pooling": choice(("none", "partial", "complete"))},
            2: {"pooling": choice(("none", "partial", "complete"))},
            3: {"pooling": choice(("none", "partial", "complete"))},
        }

        cls.hierarchy = NestedHierarchy(
            test_dataset,
            cls.nesting_levels,
        )
        cls.coords = cls.hierarchy.coords.copy()
        cls.coords["behavior"] = ("sleeping", "eating")

        cls.non_leaf_dims = {
            member.node.dim_name
            for level, details in cls.hierarchy.levels.items()
            for member in details
            if member.depth < cls.hierarchy.depth and level is not ROOT_LEVEL
        }

    @pytest.mark.parametrize(
        "nesting_levels",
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
    def test_number_coefs(self, nesting_levels):
        hierarchy = NestedHierarchy(
            test_dataset,
            nesting_levels,
        )
        coords = hierarchy.coords.copy()
        coords["behavior"] = ("sleeping", "eating")

        with pm.Model(coords=coords) as model:
            coefs, coefs_in_levels, _ = make_hierarchical_coefs(
                hierarchy=hierarchy,
                prior_mu=0,
                prior_mu_sigma=1,
                name_prefix="prefix",
                coef_dims="behavior",
                parametrization=None,
                parametrized_by_level=None,
                level_scale_kwargs=dict(
                    tuple(self.level_scale_kwargs.items())[: len(nesting_levels)]
                ),
            )

        leafs = hierarchy.levels[hierarchy.depth_to_level[hierarchy.depth]]
        assert len(coefs) == len(leafs)
        for leaf, (coef, observation_indexes) in zip(leafs, coefs.items()):
            assert isinstance(coef, TensorVariable)
            if isinstance(leaf.observation_indexes, slice):
                assert isinstance(observation_indexes, slice)
                assert leaf.observation_indexes.start == observation_indexes.start
                assert leaf.observation_indexes.stop == observation_indexes.stop
            else:
                assert np.all(leaf.observation_indexes == observation_indexes)
        assert all(
            len(rvs)
            == len(hierarchy.levels[hierarchy.depth_to_level[hierarchy.level_depth[level] - 1]])
            for level, rvs in coefs_in_levels.items()
        )

    @pytest.mark.parametrize(
        "parametrization",
        [
            None,
            "centered",
            "non-centered",
            "zero-sum",
            "per_dim",
            "per_level",
        ],
    )
    def test_parametrization(self, parametrization):
        parametrized_by_level = False

        if parametrization == "per_dim":
            parametrization = {
                dim: choice(("centered", "non-centered", "zero-sum")) for dim in self.non_leaf_dims
            }
        elif parametrization == "per_level":
            parametrized_by_level = True
            parametrization = {
                i + 1: choice(("centered", "non-centered", "zero-sum"))
                for i in range(len(self.nesting_levels))
            }

        with pm.Model(coords=self.coords) as model:
            make_hierarchical_coefs(
                hierarchy=self.hierarchy,
                name_prefix="test",
                coef_dims="behavior",
                parametrization=parametrization,
                parametrized_by_level=parametrized_by_level,
                level_scale_kwargs=self.level_scale_kwargs,
            )

        def assert_centered_vars(dim, model):
            assert_distribution_class(model[f"test_coefs_{dim}"], pm.Normal)

        def assert_non_centered_vars(dim, model):
            assert_distribution_class(model[f"test_coefs_{dim}_raw"], pm.Normal)
            assert model[f"test_coefs_{dim}"] in model.deterministics

        def assert_zerosum_vars(dim, model):
            assert_distribution_class(model[f"test_coefs_{dim}_raw_truncated_"], pm.Normal)
            assert model[f"test_coefs_{dim}_raw"] in model.deterministics
            assert model[f"test_coefs_{dim}"] in model.deterministics

        if parametrized_by_level:
            for dim in self.non_leaf_dims:
                level = len(dim.split("_"))
                if parametrization[level] == "centered":
                    assert_centered_vars(dim, model)
                elif parametrization[level] == "non-centered":
                    assert_non_centered_vars(dim, model)
                elif parametrization[level] == "zero-sum":
                    assert_zerosum_vars(dim, model)
        # Parametrized by dim
        elif isinstance(parametrization, dict):
            for dim in self.non_leaf_dims:
                if parametrization[dim] == "centered":
                    assert_centered_vars(dim, model)
                elif parametrization[dim] == "non-centered":
                    assert_non_centered_vars(dim, model)
                elif parametrization[dim] == "zero-sum":
                    assert_zerosum_vars(dim, model)
        elif parametrization == "centered":
            for dim in self.non_leaf_dims:
                assert_centered_vars(dim, model)
        elif parametrization is None or parametrization == "non-centered":
            for dim in self.non_leaf_dims:
                assert_non_centered_vars(dim, model)
        elif parametrization == "zero-sum":
            for dim in self.non_leaf_dims:
                assert_zerosum_vars(dim, model)
        else:
            raise ValueError

    def test_invalid_parametrization(self):
        with pm.Model(coords=self.coords) as model:
            with pytest.raises(ValueError, match="^parameterization must be one of"):
                make_hierarchical_coefs(
                    hierarchy=self.hierarchy,
                    name_prefix="test",
                    coef_dims="behavior",
                    parametrization="bananas",
                    level_scale_kwargs=self.level_scale_kwargs,
                )

    def test_unsafe_parametrization(self):
        # The group dim inside each cage has a shape of 1
        nesting_levels = ["cage", "group", "ids"]

        hierarchy = NestedHierarchy(
            test_dataset,
            nesting_levels,
        )
        coords = hierarchy.coords.copy()
        coords["behavior"] = ("sleeping", "eating")

        # Test that default is fine
        with pm.Model(coords=coords) as model:
            make_hierarchical_coefs(
                hierarchy=hierarchy,
                name_prefix="test",
                coef_dims="behavior",
            )

        with pm.Model(coords=coords) as model:
            with pytest.raises(ValueError, match="zero-sum parametrization cannot be used"):
                make_hierarchical_coefs(
                    hierarchy=hierarchy,
                    name_prefix="test",
                    coef_dims="behavior",
                    parametrization="zero-sum",
                )

    @pytest.mark.parametrize("parametrized_by_level", (True, False))
    def test_parametrization_key_type_check(self, parametrized_by_level):
        with pm.Model(coords=self.coords) as model:
            with pytest.raises(TypeError, match="All keys of parametrization must be of type"):
                make_hierarchical_coefs(
                    hierarchy=self.hierarchy,
                    parametrization={"0" if parametrized_by_level else 0: "non-centered"},
                    parametrized_by_level=parametrized_by_level,
                )
