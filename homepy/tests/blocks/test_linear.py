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

import pytensor
import pytensor.graph
import pymc as pm
import pytest

from pytensor import tensor as pt
from homepy.blocks import SortNestedHierarchies
from homepy.blocks.linear import (
    BaselineActivity,
    LinearLongTermTrend,
    QuadraticLongTermTrend,
)
from homepy.models import Model
from homepy.nested_hierarchy_rvs import make_hierarchical_coefs
from homepy.nested_hierarchy_utils import NestedHierarchy
from homepy.tests.utils import fake_dataset


@pytest.mark.parametrize("block", (BaselineActivity, LinearLongTermTrend, QuadraticLongTermTrend))
@pytest.mark.parametrize(
    "nested_hierarchies",
    (
        ["group"],
        ["group", "cage", "ids"],
    ),
)
@pytest.mark.parametrize("coef_dims", (None, "feature"))
def test_make_latent_rvs(block, nested_hierarchies, coef_dims):
    hierarchy = NestedHierarchy(fake_dataset, nested_hierarchies)
    extra_coords = dict(observation=fake_dataset.index)
    if coef_dims is not None:
        extra_coords[coef_dims] = ["A", "B"]

    if len(nested_hierarchies) > 1:
        coefs_kwargs = dict(
            name_prefix="test",
            parametrization={1: "non-centered", 2: "centered"},
            parametrized_by_level=True,
            level_scale_kwargs={
                1: {"pooling": "complete"},
                2: {"pooling": "partial"},
                3: {"pooling": "none"},
            },
        )
    else:
        coefs_kwargs = dict(
            name_prefix="test",
            parametrization={1: "non-centered"},
            parametrized_by_level=True,
            level_scale_kwargs={
                1: {"pooling": "complete"},
            },
        )

    with pm.Model(coords={**hierarchy.coords, **extra_coords}) as manual_model:
        make_hierarchical_coefs(hierarchy, **coefs_kwargs)

    if block is not BaselineActivity:
        coefs_kwargs["time_column"] = "normalized_time"

    with pm.Model(coords=extra_coords) as model:
        log_mu = block().make_latent_rvs(
            data=fake_dataset,
            config={
                block.default_config_key: dict(
                    nested_hierarchies=nested_hierarchies,
                    coef_dims=coef_dims,
                    **coefs_kwargs,
                ),
            },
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
    log_mu_ancestros = set(pytensor.graph.ancestors([log_mu]))
    for rv in model.free_RVs:
        assert rv in log_mu_ancestros


@pytest.fixture(scope="module")
def sample_baseline_model():
    config = dict(
        hierarchies=dict(
            nested_hierarchies=["group", "cage", "ids"],
            time_columns=["week"],
        ),
        baseline_activity=dict(
            name_prefix="test",
            nested_hierarchies=["group", "cage", "ids"],
            coef_dims="feature",
        ),
    )

    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        baseline_activity=BaselineActivity,
    )

    coords = dict(
        observation=fake_dataset.index,
        feature=["A", "B"],
    )

    model = Model(
        blocks_config,
        data=fake_dataset,
        config=config,
        coords=coords,
    )

    idata = model.fit(tune=50, draws=50, chains=2)
    return model, idata, model.blocks[1]


@pytest.fixture(scope="module")
def sample_linear_trend_model():
    config = dict(
        hierarchies=dict(
            nested_hierarchies=["group", "cage", "ids"],
            time_columns=["week"],
        ),
        linear_long_term_trend=dict(
            name_prefix="test",
            nested_hierarchies=["group", "cage", "ids"],
            coef_dims="feature",
            time_column="normalized_time",
        ),
    )

    blocks_config = dict(
        hierarchies=SortNestedHierarchies, linear_long_term_trend=LinearLongTermTrend
    )

    coords = dict(
        observation=fake_dataset.index,
        feature=["A", "B"],
    )

    model = Model(
        blocks_config,
        data=fake_dataset,
        config=config,
        coords=coords,
    )

    idata = model.fit(tune=50, draws=50, chains=2)
    return model, idata, model.blocks[1]


@pytest.fixture(scope="module")
def sample_quadratic_trend_model():
    config = dict(
        hierarchies=dict(
            nested_hierarchies=["group", "cage", "ids"],
            time_columns=["week"],
        ),
        quadratic_long_term_trend=dict(
            name_prefix="test",
            nested_hierarchies=["group", "cage", "ids"],
            coef_dims="feature",
            time_column="normalized_time",
        ),
    )

    blocks_config = dict(
        hierarchies=SortNestedHierarchies, quadratic_long_term_trend=QuadraticLongTermTrend
    )

    coords = dict(
        observation=fake_dataset.index,
        feature=["A", "B"],
    )

    model = Model(
        blocks_config,
        data=fake_dataset,
        config=config,
        coords=coords,
    )

    idata = model.fit(tune=50, draws=50, chains=2)
    return model, idata, model.blocks[1]


@pytest.mark.parametrize(
    "sample_linear_model",
    (
        "sample_baseline_model",
        "sample_linear_trend_model",
        "sample_quadratic_trend_model",
    ),
)
def test_make_summaries_and_plots(sample_linear_model, request):
    model, idata, block = request.getfixturevalue(sample_linear_model)

    config = {
        block.default_config_key: dict(
            coefficients=dict(
                name_prefix="test",
            ),
            weights=dict(
                name_prefix="test",
                kind="stats",
            ),
            relative_difference=dict(
                name_prefix="test",
                reference="A",
                kind="diagnostics",
            ),
        )
    }

    ret = model.make_summaries(idata, config=config)[block.default_config_key]
    assert len(ret) == 3

    ret = model.make_plots(idata, config=config)[block.default_config_key]
    assert len(ret) == 3


@pytest.mark.parametrize(
    "sample_linear_model",
    (
        "sample_baseline_model",
        "sample_linear_trend_model",
        "sample_quadratic_trend_model",
    ),
)
def test_relative_difference_random_effects(sample_linear_model, request):
    model, idata, block = request.getfixturevalue(sample_linear_model)

    ret = block.calculate_relative_difference(
        idata,
        name_prefix=f"test",
        reference="A",
    )
    assert ret is not None


@pytest.mark.parametrize("block", (LinearLongTermTrend, QuadraticLongTermTrend))
def test_linear_hardcoded_time_column_warning(block):
    config = dict(
        linear_block=dict(
            coef_dims="feature",
        ),
    )
    blocks_config = dict(linear_block=block)
    coords = dict(
        observation=fake_dataset.index,
        feature=["A"],
    )

    with pytest.warns(FutureWarning, match="block now requires an explicit time_column"):
        Model(
            blocks_config,
            data=fake_dataset,
            config=config,
            coords=coords,
        )

    config["linear_block"]["time_column"] = "normalized_time"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Model(
            blocks_config,
            data=fake_dataset,
            config=config,
            coords=coords,
        )
