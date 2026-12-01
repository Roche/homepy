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


import pytest

from homepy import blocks
from homepy.models import Model
from homepy.tests.utils import fake_dataset

try:
    import jax

    gpu_available = jax.default_backend() != "cpu"
except ImportError:
    gpu_available = False


@pytest.mark.skipif(not gpu_available, reason="GPU is required for test")
def test_gpu_sampling():
    observed_features = ["featureA", "featureB"]
    config = dict(
        hierarchies={
            "nested_hierarchy": ["group", "cage", "ids"],
            "time_columns": ["week", "bins"],
        },
        baseline_activity={
            "nested_hierarchies": ["group", "cage", "ids"],
            "name_prefix": "intercept",
            "level_scale_kwargs": {2: {"pooling": "complete"}, 3: {"pooling": "complete"}},
            "prior_mu": 4,
            "prior_mu_sigma": 1,
            "parametrization": "non-centered",
            "coef_dims": "feature",
        },
        linear_long_term_trend={
            "nested_hierarchies": ["group", "cage"],
            "name_prefix": "long_term_slope",
            "level_scale_kwargs": {
                1: {"learnable": False, "value": 1 / 52},
                2: {
                    "pooling": "complete",
                    "value": 1 / 52,
                    "prior_kwargs": {"sigma": 1 / 52},
                },
            },
            "prior_mu": -1 / 52,
            "prior_mu_sigma": 1 / 52,
            "coef_dims": "feature",
        },
        within_block_gp={
            "nested_hierarchies": ["group", "cage", "ids"],
            "level_scale_kwargs": {2: {"pooling": "complete"}, 3: {"pooling": "complete"}},
            "level_kernel_kwargs": {
                0: {"kernel": "Periodic(1, period=144, ls=0.4)", "zerosum": True},
                1: {"kernel": "ExpQuad(1, 10)"},
                2: {"kernel": "ExpQuad(1, 10)"},
                3: {"kernel": "ExpQuad(1, 10)"},
            },
            "coef_dims": "feature",
        },
        likelihood={
            "observed_features": observed_features,
            "observed_dims": ["observation", "feature"],
            "link_function": "exp",
            "concentration_dist": "Exponential",
            "concentration_name": "concentration",
            "concentration_prior": [1],
            "rv_name": "y",
        },
        zi_likelihood={
            "observed_features": observed_features,
            "observed_dims": ["observation", "feature"],
            "link_function": "exp",
            "concentration_dist": "Exponential",
            "concentration_name": "concentration",
            "concentration_prior": [1],
            "zero_rate_dist": "Beta",
            "zero_rate_name": "zero_rate",
            "zero_rate_prior": [10, 1],
            "rv_name": "y",
        },
    )

    blocks_config = dict(
        hierarchies=blocks.SortNestedHierarchies,
        baseline_activity=blocks.BaselineActivity,
        linear_long_term_trend=blocks.LinearLongTermTrend,
        within_block_gp=blocks.WithinBlockGP,
        zi_likelihood=blocks.ZeroInfNegBinLikelihood,
    )

    coords = {"observation": fake_dataset.index, "feature": observed_features}

    model = Model(
        blocks_config,
        data=fake_dataset,
        config=config,
        coords=coords,
    )

    assert model.fit(tune=5, draws=5, chains=2, sample_gpu=True, chain_method="vectorized")
