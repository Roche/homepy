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

from homepy.blocks.base import SortNestedHierarchies
from homepy.blocks.likelihoods import NegBinLikelihood, ZeroInfNegBinLikelihood
from homepy.blocks.linear import (
    BaselineActivity,
    LinearLongTermTrend,
    QuadraticLongTermTrend,
)
from homepy.models.base import Model

__all__ = [
    "NegBinLinearModel",
    "NegBinVaryingIntercepts",
    "NegBinQuadraticModel",
    "ZeroInfNegBinLinearModel",
    "ZeroInfNegBinVaryingIntercepts",
    "ZeroInfNegBinQuadraticModel",
]


def NegBinLinearModel(data, config, **kwargs):
    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        baseline_activity=BaselineActivity,
        linear_long_term_trend=LinearLongTermTrend,
        likelihood=NegBinLikelihood,
    )
    return Model(blocks_config=blocks_config, data=data, config=config, **kwargs)


def NegBinVaryingIntercepts(data, config, **kwargs):
    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        baseline_activity=BaselineActivity,
        likelihood=NegBinLikelihood,
    )
    return Model(blocks_config=blocks_config, data=data, config=config, **kwargs)


def ZeroInfNegBinLinearModel(data, config, **kwargs):
    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        baseline_activity=BaselineActivity,
        linear_long_term_trend=LinearLongTermTrend,
        likelihood=ZeroInfNegBinLikelihood,
    )
    return Model(blocks_config=blocks_config, data=data, config=config, **kwargs)


def ZeroInfNegBinVaryingIntercepts(data, config, **kwargs):
    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        baseline_activity=BaselineActivity,
        likelihood=ZeroInfNegBinLikelihood,
    )
    return Model(blocks_config=blocks_config, data=data, config=config, **kwargs)


def NegBinQuadraticModel(data, config, **kwargs):
    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        baseline_activity=BaselineActivity,
        linear_long_term_trend=LinearLongTermTrend,
        quadratic_long_term_trend=QuadraticLongTermTrend,
        likelihood=NegBinLikelihood,
    )
    return Model(blocks_config=blocks_config, data=data, config=config, **kwargs)


def ZeroInfNegBinQuadraticModel(data, config, **kwargs):
    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        baseline_activity=BaselineActivity,
        linear_long_term_trend=LinearLongTermTrend,
        quadratic_long_term_trend=QuadraticLongTermTrend,
        likelihood=ZeroInfNegBinLikelihood,
    )
    return Model(blocks_config=blocks_config, data=data, config=config, **kwargs)
