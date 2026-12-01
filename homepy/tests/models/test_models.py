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


from unittest.mock import patch

import pymc as pm
import pytest

from homepy.blocks import (
    BaselineActivity,
    LinearLongTermTrend,
    NegBinLikelihood,
    QuadraticLongTermTrend,
    SortNestedHierarchies,
    WithinBlockGP,
    WithinBlockLKJCorrelatedGP,
    ZeroInfNegBinLikelihood,
)
from homepy.models import (
    NegBinLinearModel,
    NegBinQuadraticModel,
    NegBinVaryingIntercepts,
    ZeroInfNegBinLinearModel,
    ZeroInfNegBinQuadraticModel,
    ZeroInfNegBinVaryingIntercepts,
)
from homepy.models.gp import (
    NegBinFullCorrelatedModel,
    NegBinFullModel,
    ZeroInfNegBinFullCorrelatedModel,
    ZeroInfNegBinFullModel,
)
from homepy.tests.utils import fake_dataset


@pytest.mark.parametrize(
    "model, blocks_config, extra_config_fn",
    [
        # GP models
        (
            NegBinFullModel,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                linear_long_term_trend=LinearLongTermTrend,
                quadratic_long_term_trend=QuadraticLongTermTrend,
                within_block_gp=WithinBlockGP,
                likelihood=NegBinLikelihood,
            ),
            lambda config: config["likelihood"].update({"concentration_prior": (1,)}),
        ),
        (
            ZeroInfNegBinFullModel,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                linear_long_term_trend=LinearLongTermTrend,
                quadratic_long_term_trend=QuadraticLongTermTrend,
                within_block_gp=WithinBlockGP,
                likelihood=ZeroInfNegBinLikelihood,
            ),
            lambda config: config["likelihood"].update(
                {
                    "concentration_prior": (1,),
                    "zero_rate_prior": (1, 1),
                }
            ),
        ),
        (
            NegBinFullCorrelatedModel,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                linear_long_term_trend=LinearLongTermTrend,
                within_block_correlated_gp=WithinBlockLKJCorrelatedGP,
                likelihood=NegBinLikelihood,
            ),
            lambda config: config["likelihood"].update({"concentration_prior": (1,)}),
        ),
        (
            ZeroInfNegBinFullCorrelatedModel,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                linear_long_term_trend=LinearLongTermTrend,
                within_block_correlated_gp=WithinBlockLKJCorrelatedGP,
                likelihood=ZeroInfNegBinLikelihood,
            ),
            lambda config: config["likelihood"].update(
                {
                    "concentration_prior": (1,),
                    "zero_rate_prior": (1, 1),
                }
            ),
        ),
        # Linear models
        (
            NegBinLinearModel,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                linear_long_term_trend=LinearLongTermTrend,
                likelihood=NegBinLikelihood,
            ),
            lambda config: config["likelihood"].update({"concentration_prior": (1,)}),
        ),
        (
            NegBinVaryingIntercepts,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                likelihood=NegBinLikelihood,
            ),
            lambda config: config["likelihood"].update({"concentration_prior": (1,)}),
        ),
        (
            NegBinQuadraticModel,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                linear_long_term_trend=LinearLongTermTrend,
                quadratic_long_term_trend=QuadraticLongTermTrend,
                likelihood=NegBinLikelihood,
            ),
            lambda config: config["likelihood"].update({"concentration_prior": (1,)}),
        ),
        (
            ZeroInfNegBinLinearModel,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                linear_long_term_trend=LinearLongTermTrend,
                likelihood=ZeroInfNegBinLikelihood,
            ),
            lambda config: config["likelihood"].update(
                {
                    "concentration_prior": (1,),
                    "zero_rate_prior": (1, 1),
                }
            ),
        ),
        (
            ZeroInfNegBinVaryingIntercepts,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                likelihood=ZeroInfNegBinLikelihood,
            ),
            lambda config: config["likelihood"].update(
                {
                    "concentration_prior": (1,),
                    "zero_rate_prior": (1, 1),
                }
            ),
        ),
        (
            ZeroInfNegBinQuadraticModel,
            dict(
                hierarchies=SortNestedHierarchies,
                baseline_activity=BaselineActivity,
                linear_long_term_trend=LinearLongTermTrend,
                quadratic_long_term_trend=QuadraticLongTermTrend,
                likelihood=ZeroInfNegBinLikelihood,
            ),
            lambda config: config["likelihood"].update(
                {
                    "concentration_prior": (1,),
                    "zero_rate_prior": (1, 1),
                }
            ),
        ),
    ],
)
def test_predefined_models(model, blocks_config, extra_config_fn):
    """This test merely checks that the model block_config are not accidentally changed"""

    data = (1, 2, 3)
    config = {"key": "value"}
    kwargs = {"kwarg": "value"}

    # Don't do anything inside init
    with patch(
        "homepy.models.base.Model.__init__",
        side_effect=lambda *args, **kwargs: None,
    ) as mocked_model:
        model(data, config, **kwargs)

    mocked_model.assert_called_once_with(
        blocks_config=blocks_config,
        data=data,
        config=config,
        **kwargs,
    )

    # Test we can create model
    config = {key: {"coef_dims": "feature"} for key in blocks_config.keys()}
    config["hierarchies"]["nested_hierarchy"] = ["group", "cage", "ids"]
    config["likelihood"] = {
        "observed_features": ["featureA", "featureB"],
        "observed_dims": ["observation", "feature"],
    }
    extra_config_fn(config)
    coords = {"observation": fake_dataset.index, "feature": ["A", "B"]}

    pymc_model = model(fake_dataset, config=config, coords=coords).model
    assert pymc_model.free_RVs

    # Test we can take a random draw from the model and evaluate logp at initial_point
    pm.draw(pymc_model.unobserved_RVs + pymc_model.observed_RVs, draws=1, random_seed=43)
    pymc_model.check_start_vals(pymc_model.initial_point(43))
