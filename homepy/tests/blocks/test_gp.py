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


import re
import sys
import warnings

from random import choice

import pytensor
import numpy as np
import pymc as pm
import pytest

from pytensor import tensor as pt
from pytensor.tensor.variable import TensorVariable
from homepy.blocks.base import SortNestedHierarchies
from homepy.blocks.distributions import HyperballUniformRV
from homepy.blocks.gp import (
    WithinBlockCorrelatedGP,
    WithinBlockCorrelatedGPBase,
    WithinBlockGP,
    WithinBlockLKJCorrelatedGP,
    make_centered_gp_eigendecomp,
    make_covariance_kernel,
    make_hierarchical_gps_eigenfunctions,
)
from homepy.models.base import Model
from homepy.nested_hierarchy_utils import ROOT_LEVEL, NestedHierarchy
from homepy.tests.test_nested_hierarchy_rvs import assert_distribution_class
from homepy.tests.utils import fake_dataset, test_dataset
from pymc.gp.cov import *  # pylint: disable=wildcard-import


@pytest.mark.parametrize(
    "kernel_spec",
    [
        "ExpQuad(1, 1)",
        "Periodic(1, 1, 1)",
        "ExpQuad(1, 1) + Periodic(1, 1, 1)",
        "2 * ExpQuad(1, 1)",
        "ExpQuad(1, 1)**2",
        "(2 * ExpQuad(1, 1) + Periodic(1, 1, 1) ** 2) * Matern32(1, ls=10)",
        "-5 + ExpQuad(1, 1)",
    ],
)
def test_make_covariance_kernel(kernel_spec):
    kernel = make_covariance_kernel(kernel_spec)
    expected_kernel = eval(kernel_spec)
    assert isinstance(kernel, type(expected_kernel))
    X = np.linspace(-10, 10, 11)[:, None]
    np.testing.assert_allclose(kernel(X).eval(), expected_kernel(X).eval())


@pytest.mark.parametrize(
    ["kernel_spec", "error", "match"],
    [
        [
            "print('hello')",
            ValueError,
            "Kernel spec strings can only include calls to PyMC covariance kernels",
        ],
        ["import hello", SyntaxError, "Failed to parse the kernel spec string"],
        ["ExpQuad(1, 1) - Periodic(1, 1, 1)", TypeError, "unsupported operand type(s) for -"],
        ["ExpQuad(1, 1) / Periodic(1, 1, 1)", TypeError, "unsupported operand type(s) for /"],
        ["1 + 1", TypeError, "The kernel spec must produce a PyMC Covariance instance"],
        ["ExpQuad(1, 1)**2; 1 + 1", SyntaxError, "Failed to parse the kernel spec string"],
        [
            "HackClass(1, 1)",
            ValueError,
            "Kernel spec strings can only include calls to PyMC covariance kernels",
        ],
        [
            "ExpQuad(1, 1) if True else 5",
            TypeError,
            "The kernel spec allows for a very limited subset of features",
        ],
    ],
)
def test_make_covariance_kernel_fails(kernel_spec, error, match):
    class HackClass(pm.gp.cov.Covariance):
        def __init__(self, *args, **kwargs):
            print("Devlish hack", file=sys.stdout)
            super().__init__(*args, **kwargs)

    with pytest.raises(error, match=re.escape(match)):
        make_covariance_kernel(kernel_spec)


@pytest.mark.parametrize(
    "variance_limit, expected_comps",
    [
        (0.0, 1),
        (0.01, 1),
        (0.49, 2),
        (0.51, 3),
        (0.99, 4),
        (1.00, 4),
        (1.01, 4),  # Simulate precision issue where variances don't add up to variance_limit
    ],
)
def test_make_centered_gp_eigendecomp_variance_limit(variance_limit, expected_comps):
    time = np.arange(4)
    kernel = lambda X: pt.eye(len(X))
    out = make_centered_gp_eigendecomp(time, kernel, variance_limit=variance_limit, zerosum=False)
    assert out.shape == (4, expected_comps)
    assert np.allclose(out, np.eye(4)[:, -expected_comps:])


@pytest.mark.parametrize(
    "variance_limit, expected_comps",
    [
        (0.0, 1),
        (0.01, 1),
        (0.49, 1),
        (0.51, 2),
        (0.99, 3),
        (1.00, 3),
        (1.01, 4),  # Simulate precision issue where variances don't add up to variance_limit
    ],
)
def test_make_centered_gp_eigendecomp_variance_limit_legacy(variance_limit, expected_comps):
    time = np.arange(4)
    kernel = lambda X: pt.eye(len(X))
    out = make_centered_gp_eigendecomp(
        time, kernel, variance_limit=variance_limit, zerosum=False, legacy_variance_limit_rule=True
    )
    assert out.shape == (4, expected_comps)
    assert np.allclose(out, np.eye(4)[:, -expected_comps:])


@pytest.mark.parametrize("zerosum", (True, False))
@pytest.mark.parametrize(
    "kernel",
    (
        lambda X: pt.eye(len(X)),
        "ExpQuad(1, 1)",
        "Periodic(1, 1, 1)",
        "ExpQuad(1, 1) + Periodic(1, 1, 1)",
        "2 * ExpQuad(1, 1)",
        "ExpQuad(1, 1)**2",
        "(2 * ExpQuad(1, 1) + Periodic(1, 1, 1) ** 2) * Matern32(1, ls=10)",
        "-5 + ExpQuad(1, 1)",
    ),
)
def test_make_centered_gp_eigendecomp_zerosum(zerosum, kernel):
    time = np.arange(10)

    if isinstance(kernel, str):
        kernel = make_covariance_kernel(kernel)

    out = make_centered_gp_eigendecomp(time, kernel, variance_limit=1, zerosum=zerosum)

    if zerosum:
        assert np.all(np.isclose(out.sum(axis=0), 0, atol=1e-6))
    else:
        assert not np.all(np.isclose(out.sum(axis=0), 0, atol=1e-3))


class TestMakeHierarchicalGpsEigenfunctions:
    @classmethod
    def setup_class(cls):
        cls.nesting_levels = ["group", "cage", "ids"]
        cls.hierarchy = NestedHierarchy(
            fake_dataset,
            cls.nesting_levels,
        )
        bins_idx, cls.time_bin = (np.asarray(_) for _ in fake_dataset.week.factorize(sort=True))
        cls.default_kernel = make_covariance_kernel("ExpQuad(1, 1)")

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
            fake_dataset,
            nesting_levels,
        )

        level_kwargs = {}
        for level in range(len(nesting_levels) + 1):
            level_kwargs[level] = dict(
                kernel=choice(
                    (
                        "ExpQuad(1, 1)",
                        "Periodic(1, 1, 1)",
                        "ExpQuad(1, 1) + Periodic(1, 1, 1)",
                        "2 * ExpQuad(1, 1)",
                        "ExpQuad(1, 1)**2",
                        "(2 * ExpQuad(1, 1) + Periodic(1, 1, 1) ** 2) * Matern32(1, ls=10)",
                        "-5 + ExpQuad(1, 1)",
                    )
                ),
                variance_limit=choice((0, 0.25, 0.8, 0.95, 1.0)),
                zerosum=choice((True, False)),
            )

        with pm.Model() as model:
            eigenfuncs = make_hierarchical_gps_eigenfunctions(
                hierarchy=hierarchy,
                time=self.time_bin,
                name_prefix="prefix",
                level_kwargs=level_kwargs,
            )

        expected_coords = (f"prefix_basis",) + tuple(
            f"prefix_{level}_basis" for level in nesting_levels
        )
        assert len(eigenfuncs) == len(expected_coords) == len(level_kwargs)
        assert expected_coords == tuple(model.coords.keys())

        for (eigenfunc, _), kwargs in zip(eigenfuncs.values(), level_kwargs.values()):
            kwargs_ = kwargs.copy()
            kernel = make_covariance_kernel(kwargs_.pop("kernel"))
            np.testing.assert_allclose(
                make_centered_gp_eigendecomp(self.time_bin, kernel, **kwargs_),
                eigenfunc,
            )

    def test_defaults(self):
        with pm.Model() as model:
            eigenfuncs = make_hierarchical_gps_eigenfunctions(
                hierarchy=self.hierarchy,
                time=self.time_bin,
                level_kwargs=None,
                name_prefix="gp",
            )

        expected_coords = (f"gp_basis",) + tuple(
            f"gp_{level}_basis" for level in self.nesting_levels
        )
        assert len(eigenfuncs) == len(expected_coords)
        assert expected_coords == tuple(model.coords.keys())

        for level, (eigenfunc, _) in eigenfuncs.items():
            np.testing.assert_allclose(
                make_centered_gp_eigendecomp(
                    self.time_bin, kernel=self.default_kernel, zerosum=level > 0.0
                ),
                eigenfunc,
            )

    def test_repeated_coords(self):
        with pm.Model() as model:
            make_hierarchical_gps_eigenfunctions(
                hierarchy=self.hierarchy,
                time=self.time_bin,
                level_kwargs=None,
            )

            make_hierarchical_gps_eigenfunctions(
                hierarchy=self.hierarchy,
                time=self.time_bin,
                level_kwargs=None,
                name_prefix="Something",
            )

            with pytest.raises(AssertionError, match="^Repeated coordinate"):
                make_hierarchical_gps_eigenfunctions(
                    hierarchy=self.hierarchy,
                    time=self.time_bin,
                    level_kwargs=None,
                )

    def test_level_kwargs_key_type_check(self):
        with pm.Model():
            with pytest.raises(TypeError, match="All keys of level_kwargs must be integers"):
                make_hierarchical_gps_eigenfunctions(
                    hierarchy=self.hierarchy,
                    time=self.time_bin,
                    level_kwargs={
                        "0": {"kernel": "ExpQuad(1, 1)"},
                        "1": {"kernel": "ExpQuad(1, 1)"},
                    },
                )


@pytest.mark.parametrize(
    "block", (WithinBlockGP, WithinBlockCorrelatedGP, WithinBlockLKJCorrelatedGP)
)
class TestWithinBlockGPMakeHierarchicalGPs:
    @classmethod
    def setup_class(cls):
        cls.nesting_levels = ["group", "cage", "ids"]
        cls.hierarchy = NestedHierarchy(
            fake_dataset,
            cls.nesting_levels,
        )
        cls.non_leaf_dims = {
            member.node.dim_name
            for level, details in cls.hierarchy.levels.items()
            for member in details
            if member.depth < cls.hierarchy.depth and level is not ROOT_LEVEL
        }

        bins_idx, cls.time_bin = (np.asarray(_) for _ in fake_dataset.week.factorize(sort=True))

        cls.coords = cls.hierarchy.coords.copy()
        cls.coords["behavior"] = ("sleeping", "eating")
        cls.coords["time_bin"] = cls.time_bin

        cls.level_scale_kwargs = {
            1: {"pooling": choice(("none", "partial", "complete"))},
            2: {"pooling": choice(("none", "partial", "complete"))},
            3: {"pooling": choice(("none", "partial", "complete"))},
        }

        # cls.default_kernel = make_covariance_kernel("ExpQuad(1, 1)")
        cls.level_kernel_kwargs = {}
        for level in range(len(cls.nesting_levels) + 1):
            cls.level_kernel_kwargs[level] = dict(
                kernel=choice(
                    (
                        "ExpQuad(1, 1)",
                        "Periodic(1, 1, 1)",
                        "ExpQuad(1, 1) + Periodic(1, 1, 1)",
                        "2 * ExpQuad(1, 1)",
                        "ExpQuad(1, 1)**2",
                        "(2 * ExpQuad(1, 1) + Periodic(1, 1, 1) ** 2) * Matern32(1, ls=10)",
                        "-5 + ExpQuad(1, 1)",
                    )
                ),
                variance_limit=choice((0, 0.25, 0.8, 0.95, 1.0)),
                zerosum=choice((True, False)),
            )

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
    def test_number_gps(self, nesting_levels, block):
        hierarchy = NestedHierarchy(
            test_dataset,
            nesting_levels,
        )
        coords = hierarchy.coords.copy()
        coords["behavior"] = ("sleeping", "eating")
        coords["time_bin"] = self.time_bin

        with pm.Model(coords=coords) as model:
            gps, gps_in_level, scales_in_level = block.make_hierarchical_gps(
                hierarchy=hierarchy,
                time=self.time_bin,
                name_prefix="prefix",
                coef_dims="behavior",
                parametrization=None,
                parametrized_by_level=False,
                level_kernel_kwargs=self.level_kernel_kwargs,
                level_scale_kwargs=dict(
                    tuple(self.level_scale_kwargs.items())[: len(nesting_levels)]
                ),
            )

        leafs = hierarchy.levels[hierarchy.depth_to_level[hierarchy.depth]]
        assert len(gps) == len(leafs)
        for leaf, (coef, observation_indexes) in zip(leafs, gps.items()):
            assert isinstance(coef, TensorVariable)
            if isinstance(leaf.observation_indexes, slice):
                assert isinstance(observation_indexes, slice)
                assert leaf.observation_indexes.start == observation_indexes.start
                assert leaf.observation_indexes.stop == observation_indexes.stop
            else:
                assert np.all(leaf.observation_indexes == observation_indexes)
        all(
            len(rvs)
            == len(hierarchy.levels[hierarchy.depth_to_level[hierarchy.level_depth[level] - 1]])
            for level, rvs in gps_in_level.items()
        )

    @pytest.mark.parametrize(
        "parametrization",
        [
            None,
            "non-centered",
            "zero-sum",
            "per_dim",
            "per_level",
        ],
    )
    def test_parametrization(self, parametrization, block):
        parametrized_by_level = False

        if parametrization == "per_dim":
            parametrization = {
                dim: choice(("non-centered", "zero-sum")) for dim in self.non_leaf_dims
            }
        elif parametrization == "per_level":
            parametrized_by_level = True
            parametrization = {
                i + 1: choice(("non-centered", "zero-sum")) for i in range(len(self.nesting_levels))
            }

        with pm.Model(coords=self.coords) as model:
            block.make_hierarchical_gps(
                hierarchy=self.hierarchy,
                time=self.time_bin,
                name_prefix="test",
                coef_dims="behavior",
                parametrization=parametrization,
                parametrized_by_level=parametrized_by_level,
                level_kernel_kwargs=self.level_kernel_kwargs,
                level_scale_kwargs=self.level_scale_kwargs,
            )

        def assert_non_centered_vars(dim, model):
            assert_distribution_class(model[f"test_coefs_{dim}"], pm.Normal)

        def assert_zero_sum_vars(dim, model):
            assert_distribution_class(model[f"test_coefs_{dim}_truncated_"], pm.Normal)
            assert model[f"test_coefs_{dim}"] in model.deterministics

        if parametrized_by_level:
            for dim in self.non_leaf_dims:
                level = len(dim.split("_"))
                if parametrization[level] == "non-centered":
                    assert_non_centered_vars(dim, model)
                else:
                    assert_zero_sum_vars(dim, model)
        # Parametrized by dim
        elif isinstance(parametrization, dict):
            for dim in self.non_leaf_dims:
                if parametrization[dim] == "non-centered":
                    assert_non_centered_vars(dim, model)
                else:
                    assert_zero_sum_vars(dim, model)
        elif parametrization is None or parametrization == "non-centered":
            for dim in self.non_leaf_dims:
                assert_non_centered_vars(dim, model)
        elif parametrization == "zero-sum":
            for dim in self.non_leaf_dims:
                assert_zero_sum_vars(dim, model)
        else:
            raise ValueError

    def test_invalid_parametrization(self, block):
        with pm.Model(coords=self.coords) as model:
            with pytest.raises(ValueError, match="^GPs only allow"):
                block.make_hierarchical_gps(
                    hierarchy=self.hierarchy,
                    time=self.time_bin,
                    name_prefix="test",
                    coef_dims="behavior",
                    parametrization="bananas",
                    level_kernel_kwargs=self.level_kernel_kwargs,
                    level_scale_kwargs=self.level_scale_kwargs,
                )

    def test_unsafe_parametrization(self, block):
        # The group dim inside each cage has a shape of 1
        nesting_levels = ["cage", "group", "ids"]

        hierarchy = NestedHierarchy(
            fake_dataset,
            nesting_levels,
        )
        coords = hierarchy.coords.copy()
        coords["behavior"] = ("sleeping", "eating")
        coords["time_bin"] = self.time_bin

        # Test that default is fine
        with pm.Model(coords=coords) as model:
            block.make_hierarchical_gps(
                hierarchy=hierarchy,
                time=self.time_bin,
                name_prefix="gp",
                coef_dims="behavior",
            )

        with pm.Model(coords=coords) as model:
            with pytest.raises(ValueError, match=r"zero-sum parametrization cannot be used"):
                block.make_hierarchical_gps(
                    hierarchy=hierarchy,
                    time=self.time_bin,
                    name_prefix="gp",
                    coef_dims="behavior",
                    parametrization="zero-sum",
                )

    @pytest.mark.parametrize("parametrized_by_level", (True, False))
    def test_parametrization_key_type_check(self, block, parametrized_by_level):
        with pm.Model(coords=self.coords) as model:
            with pytest.raises(TypeError, match="All keys of parametrization must be of type"):
                block.make_hierarchical_gps(
                    hierarchy=self.hierarchy,
                    time=self.time_bin,
                    parametrization={"0" if parametrized_by_level else 0: "non-centered"},
                    parametrized_by_level=parametrized_by_level,
                    name_prefix="test",
                    coef_dims="behavior",
                )


@pytest.mark.parametrize("dims", (2, 3, 6))
def test_build_correlator_matrix(dims):
    with pm.Model(coords={"feature": range(dims)}) as m:
        r = WithinBlockCorrelatedGP.build_correlator_matrix(
            name_prefix="prefix_",
            dim="feature",
            alpha=1.5,
        )

    # Test RV
    assert m.coords["feature_correlator_"] == (*range(dims - 1), "ignored")
    ball_rv = m["prefix_correlator"]
    assert isinstance(ball_rv.owner.op, HyperballUniformRV)
    _, size, dim, alpha = m["prefix_correlator"].owner.inputs
    assert tuple(size.eval()) == ()
    assert dim.eval() == dims
    assert alpha.eval() == 1.5

    # Test correlator matrix
    ball_testval = ball_rv.eval()
    r_eval = r.eval({ball_rv: ball_testval})
    assert r_eval.shape == (dims, dims)
    diag = np.sqrt(1 - np.sum(ball_testval**2))
    for row in range(dims):
        expected_row = ball_testval[:-1]
        expected_row = np.insert(expected_row, row, diag)
        np.testing.assert_allclose(r_eval[row], expected_row)


@pytest.mark.parametrize(
    "block", (WithinBlockGP, WithinBlockCorrelatedGP, WithinBlockLKJCorrelatedGP)
)
@pytest.mark.parametrize(
    "nested_hierarchies",
    (
        ["group"],
        ["group", "cage", "ids"],
    ),
)
@pytest.mark.parametrize("coef_dims", (None, "feature"))
def test_make_latent_rvs(block, nested_hierarchies, coef_dims):
    # Get out with invalid parametrization
    if issubclass(block, WithinBlockCorrelatedGPBase) and coef_dims is None:
        return

    hierarchy = NestedHierarchy(
        fake_dataset,
        nested_hierarchies,
    )
    bins_idx, time_bin = (np.asarray(_) for _ in fake_dataset.week.factorize(sort=True))

    extra_coords = dict(observation=fake_dataset.index)
    extra_coords["time_bin"] = time_bin

    if coef_dims is not None:
        extra_coords[coef_dims] = ["A", "B"]

    gp_kwargs = dict(
        name_prefix="test",
        coef_dims=coef_dims,
        parametrization={
            1: "zero-sum",
            2: "non-centered",
            3: "zero-sum",
        },
        parametrized_by_level=True,
        level_kernel_kwargs={
            1: {"kernel": "ExpQuad(1, 1)"},
            3: {"kernel": "ExpQuad(1, 1)"},
        },
        level_scale_kwargs={
            1: {"pooling": "complete"},
            2: {"pooling": "partial"},
        }
        if len(nested_hierarchies) > 1
        else {},
    )

    with pm.Model(coords={**hierarchy.coords, **extra_coords}) as manual_model:
        block.make_hierarchical_gps(hierarchy, time_bin, **gp_kwargs)

    with pm.Model(coords=extra_coords) as model:
        block_instance = block()
        log_mu = block_instance.make_latent_rvs(
            data=fake_dataset,
            config={
                block.default_config_key: dict(
                    nested_hierarchies=nested_hierarchies,
                    time_column="bins",
                    **gp_kwargs,
                ),
            },
        )
    assert set(block_instance.level_random_effects) == {"gp", "weight"}
    assert all(
        len(rvs)
        == len(hierarchy.levels[hierarchy.depth_to_level[hierarchy.level_depth[level] - 1]])
        for level, rvs in block_instance.level_random_effects["gp"].items()
    )

    assert set(manual_model.coords.keys()) == set(model.coords.keys())
    assert set(manual_model.named_vars.keys()) == set(model.named_vars.keys())

    expected_shape = (fake_dataset.shape[0],)
    if coef_dims is not None:
        expected_shape += (len(extra_coords[coef_dims]),)
    assert tuple(log_mu.shape.eval()) == expected_shape

    if not isinstance(
        hierarchy.levels[hierarchy.depth_to_level[hierarchy.depth]][0].observation_indexes, slice
    ):
        assert isinstance(log_mu.owner.op, pt.subtensor.AdvancedIncSubtensor)
        assert log_mu.owner.op.set_instead_of_inc
    else:
        assert isinstance(log_mu.owner.op, pt.subtensor.IncSubtensor)
        assert log_mu.owner.op.set_instead_of_inc
    # Check that all free_RVs are in the graph of log_mu
    log_mu_ancestors = set(pytensor.graph.ancestors([log_mu]))
    for rv in model.free_RVs:
        assert rv in log_mu_ancestors


@pytest.fixture(scope="module")
def sample_within_block_gp_model():
    config = dict(
        hierarchies=dict(
            nested_hierarchies=["group", "cage", "ids"],
            time_columns=["week"],
        ),
        within_block_gp=dict(
            name_prefix="test",
            nested_hierarchies=["group", "cage", "ids"],
            coef_dims="test_feature",
            time_column="bins",
        ),
    )

    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        within_block_gp=WithinBlockGP,
    )

    coords = dict(
        observation=fake_dataset.index,
        test_feature=["A", "B"],
    )

    model = Model(
        blocks_config,
        data=fake_dataset,
        config=config,
        coords=coords,
    )

    idata = model.fit(tune=5, draws=5, chains=1)
    return model, idata, model.blocks[1]


@pytest.fixture(scope="module")
def sample_within_block_correlated_gp_model():
    config = dict(
        hierarchies=dict(
            nested_hierarchies=["group", "cage", "ids"],
            time_columns=["week"],
        ),
        within_block_correlated_gp=dict(
            name_prefix="test",
            nested_hierarchies=["group", "cage", "ids"],
            coef_dims="test_feature",
            time_column="bins",
        ),
    )

    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        within_block_correlated_gp=WithinBlockCorrelatedGP,
    )

    coords = dict(
        observation=fake_dataset.index,
        test_feature=["A", "B"],
    )

    model = Model(
        blocks_config,
        data=fake_dataset,
        config=config,
        coords=coords,
    )

    idata = model.fit(tune=5, draws=5, chains=1)
    return model, idata, model.blocks[1]


@pytest.mark.parametrize(
    "sample_gp_model",
    (
        "sample_within_block_gp_model",
        "sample_within_block_correlated_gp_model",
    ),
)
def test_make_summaries_and_plots(sample_gp_model, request):
    model, idata, block = request.getfixturevalue(sample_gp_model)

    config = {
        block.default_config_key: dict(
            weights=dict(
                name_prefix="test",
                kind="stats",
            ),
            gp=dict(
                name_prefix="test",
            ),
            relative_snr=dict(
                name_prefix="test",
                reference="A",
                observed_feature_dim="test_feature",
            ),
            signal_to_noise_ratio=dict(
                name_prefix="test",
                reference="A",
                observed_feature_dim="test_feature",
            ),
        )
    }

    ret = model.make_summaries(idata, config=config)[block.default_config_key]
    assert len(ret) == 3

    ret = model.make_plots(idata, config=config)[block.default_config_key]
    assert len(ret) == 4


@pytest.mark.parametrize(
    "sample_gp_model",
    (
        "sample_within_block_gp_model",
        "sample_within_block_correlated_gp_model",
    ),
)
@pytest.mark.parametrize("normalized", (True, False))
def test_relative_snr_snr_normalized(sample_gp_model, normalized, request):
    model, idata, block = request.getfixturevalue(sample_gp_model)

    ret = block.calculate_relative_snr(
        idata,
        normalized=normalized,
    )
    assert ret is not None


@pytest.mark.parametrize(
    "block", (WithinBlockGP, WithinBlockCorrelatedGP, WithinBlockLKJCorrelatedGP)
)
def test_gp_hardcoded_time_column_warning(block):
    config = dict(
        within_block_gp=dict(
            coef_dims="feature",
        ),
    )
    blocks_config = dict(within_block_gp=WithinBlockGP)
    coords = dict(
        observation=fake_dataset.index,
        feature=["A", "B"],
    )

    with pytest.warns(FutureWarning, match="GP blocks now require an explicit time_column"):
        Model(
            blocks_config,
            data=fake_dataset,
            config=config,
            coords=coords,
        )

    config["within_block_gp"]["time_column"] = "bins"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Model(
            blocks_config,
            data=fake_dataset,
            config=config,
            coords=coords,
        )
