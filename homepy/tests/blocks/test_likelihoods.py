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
import pandas as pd
import pymc as pm
import pytest

from pytensor import tensor as pt
from pytensor.graph.basic import equal_computations
from homepy.blocks.likelihoods import (
    GeneralizedPoissonLikelihood,
    NegBinLikelihood,
    NormalLikelihood,
    PoissonLikelihood,
    ZeroInfNegBinLikelihood,
    get_dist_from_class_or_str,
    get_link,
    parse_observed_features_and_dims,
)


def test_get_link():
    x = pt.vector("x")
    assert get_link(link_function=None)(x) is x
    with pytest.raises(TypeError):
        equal_computations([get_link(pt.sqrt)(x)], [pt.sqrt(x)])
    assert equal_computations([get_link("sqrt")(x)], [pt.sqrt(x)])
    assert equal_computations([get_link("identity_like")(x)], [pt.identity_like(x)])
    assert equal_computations([get_link("softmax")(x)], [pt.special.softmax(x)])


def test_get_link_invalid():
    with pytest.raises(TypeError, match="^Cannot understand supplied link function"):
        get_link(123)


def test_dist_from_class_or_str():
    assert get_dist_from_class_or_str("Normal") is pm.Normal
    assert get_dist_from_class_or_str(pm.Normal) is pm.Normal


def test_dist_from_class_or_str_invalid():
    msg = "^Unknown distribution"
    with pytest.raises(ValueError, match=msg):
        get_dist_from_class_or_str("Banana")

    with pytest.raises(ValueError, match=msg):
        get_dist_from_class_or_str(123)

    with pytest.raises(ValueError, match=msg):
        get_dist_from_class_or_str(pt.random.normal)


@pytest.mark.parametrize(
    "obs_features, obs_dims, exp_obs_features, exp_obs_dims, exp_feature_dims",
    [
        # Vector likelihood
        ("obs_col", "obs_dim", "obs_col", ("obs_dim",), None),
        (["obs_col"], "obs_dim", "obs_col", ("obs_dim",), None),
        (["obs_col"], ["obs_dim"], "obs_col", ("obs_dim",), None),
        # Single column likelihood
        (
            "obs_col",
            ("obs_dim", "feature_dim"),
            ["obs_col"],
            ("obs_dim", "feature_dim"),
            ("feature_dim",),
        ),
        (
            "obs_col",
            ["obs_dim", "feature_dim"],
            ["obs_col"],
            ("obs_dim", "feature_dim"),
            ("feature_dim",),
        ),
        (
            ["obs_col"],
            ["obs_dim", "feature_dim"],
            ["obs_col"],
            ("obs_dim", "feature_dim"),
            ("feature_dim",),
        ),
        (
            ["obs_col"],
            ("obs_dim", "feature_dim"),
            ["obs_col"],
            ("obs_dim", "feature_dim"),
            ("feature_dim",),
        ),
        # Double column likelihood
        (
            ["obs_col1", "obs_col2"],
            ["obs_dim", "feature_dim"],
            ["obs_col1", "obs_col2"],
            ("obs_dim", "feature_dim"),
            ("feature_dim",),
        ),
        (
            ["obs_col1", "obs_col2"],
            ("obs_dim", "feature_dim"),
            ["obs_col1", "obs_col2"],
            ("obs_dim", "feature_dim"),
            ("feature_dim",),
        ),
    ],
)
def test_parse_observed_features_and_dims(
    obs_features, obs_dims, exp_obs_features, exp_obs_dims, exp_feature_dims
):
    obs_features, obs_dims, feature_dims = parse_observed_features_and_dims(obs_features, obs_dims)
    assert obs_features == exp_obs_features
    assert obs_dims == exp_obs_dims
    assert feature_dims == exp_feature_dims


def test_parse_observed_features_and_dims_error():
    with pytest.raises(ValueError, match="^Too many observed_dims"):
        parse_observed_features_and_dims("featureA", ["observations", "features", "other_features"])

    with pytest.raises(ValueError, match="must include the feature dims when there is"):
        parse_observed_features_and_dims(["featureA", "featureB"], "observations")


@pytest.mark.parametrize(
    "likelihood, likelihood_dict, expected_op_names, not_expected_op_names",
    [
        (
            NegBinLikelihood,
            dict(concentration_prior=[1.0]),
            ("add", "exp", "exponential_rv", "negative_binomial_rv"),
            ("Abs", "sqr", "halfnormal_rv"),
        ),
        (
            NegBinLikelihood,
            dict(
                link_function="exp",
                concentration_dist=pm.Exponential,
                concentration_prior=dict(lam=pt.sqr(1.0)),
            ),
            ("add", "exp", "sqr", "exponential_rv", "negative_binomial_rv"),
            ("Abs", "halfnormal_rv"),
        ),
        (
            NegBinLikelihood,
            dict(
                link_function="abs",
                concentration_dist="HalfNormal",
                concentration_name="concentration",
                concentration_prior=None,
            ),
            ("add", "Abs", "halfnormal_rv", "negative_binomial_rv"),
            ("exp", "sqr", "exponential_rv"),
        ),
        (
            ZeroInfNegBinLikelihood,
            dict(
                concentration_prior=[1.0],
                zero_rate_prior=[1, 1],
            ),
            ("add", "exp", "exponential_rv", "beta_rv", "MixtureRV"),
            ("sigmoid", "sqr", "halfnormal_rv", "log", "uniform_rv"),
        ),
        (
            ZeroInfNegBinLikelihood,
            dict(
                link_function="exp",
                concentration_dist=pm.Exponential,
                concentration_prior=dict(lam=pt.sqr(1.0)),
                zero_rate_dist=pm.Beta,
                zero_rate_prior=dict(alpha=pt.log(10.0), beta=pt.log(10.0)),
            ),
            (
                "add",
                "exp",
                "sqr",
                "exponential_rv",
                "log",
                "beta_rv",
                "MixtureRV",
            ),
            ("sigmoid", "halfnormal_rv", "uniform_rv"),
        ),
        (
            ZeroInfNegBinLikelihood,
            dict(
                link_function="sigmoid",
                concentration_dist="HalfNormal",
                concentration_name="concentration",
                concentration_prior=None,
                zero_rate_dist="Uniform",
                zero_rate_name="zero_rate",
                zero_rate_prior=None,
            ),
            ("add", "sigmoid", "halfnormal_rv", "uniform_rv", "MixtureRV"),
            ("exp", "sqr", "exponential_rv", "log", "beta_rv"),
        ),
        (
            NormalLikelihood,
            dict(sigma_prior=[1.0]),
            ("add", "exponential_rv", "normal_rv"),
            ("exp", "sqr", "halfnormal_rv"),
        ),
        (
            NormalLikelihood,
            dict(
                link_function=None,
                sigma_dist=pm.Exponential,
                sigma_prior=dict(lam=pt.sqr(1.0)),
            ),
            ("add", "sqr", "exponential_rv", "normal_rv"),
            ("exp", "halfnormal_rv"),
        ),
        (
            NormalLikelihood,
            dict(
                link_function="exp",
                sigma_dist="HalfNormal",
                sigma_name="obs_noise",
                sigma_prior=None,
            ),
            ("add", "exp", "halfnormal_rv", "normal_rv"),
            ("sqr", "exponential_rv"),
        ),
        (
            PoissonLikelihood,
            dict(),
            ("add", "exp", "poisson_rv"),
            ("Abs",),
        ),
        (
            PoissonLikelihood,
            dict(
                link_function="abs",
            ),
            ("add", "Abs", "poisson_rv"),
            ("exp",),
        ),
        (
            GeneralizedPoissonLikelihood,
            dict(dispersion_prior=[1.0]),
            ("add", "exp", "uniform_rv", "generalized_poisson_rv"),
            ("Abs", "sqr", "beta_rv"),
        ),
        (
            GeneralizedPoissonLikelihood,
            dict(
                link_function="exp",
                dispersion_dist=pm.Uniform,
                dispersion_prior=dict(lower=-0.25, upper=pt.sqr(0.5)),
            ),
            ("add", "exp", "sqr", "uniform_rv", "generalized_poisson_rv"),
            ("Abs", "beta_rv"),
        ),
        (
            GeneralizedPoissonLikelihood,
            dict(
                link_function="abs",
                dispersion_dist="Beta",
                dispersion_name="overdispersion",
                dispersion_prior=[10, 1],
            ),
            ("add", "Abs", "beta_rv", "generalized_poisson_rv"),
            ("exp", "sqr", "uniform_rv"),
        ),
    ],
)
def test_likelihood(likelihood, likelihood_dict, expected_op_names, not_expected_op_names):
    likelihood_dict = likelihood_dict.copy()
    likelihood_dict["observed_features"] = "obs"
    likelihood_dict["observed_dims"] = "obs"
    likelihood_dict["rv_name"] = "like"

    data = pd.DataFrame(dict(obs=np.arange(3)))
    with pm.Model(coords=dict(obs=data.index)) as model:
        latent_mu = pt.scalar(f"latent_mu")
        likelihood().make_observations(
            [latent_mu], data=data, config=dict(likelihood=likelihood_dict)
        )

    fgraph = pytensor.graph.FunctionGraph(outputs=[model["like"]], clone=False)
    assert latent_mu in fgraph.inputs

    op_names = [
        str(getattr(node.op, "scalar_op", node.op)).split("{")[0]
        for node in list(fgraph.apply_nodes)
    ]
    for op_name in expected_op_names:
        assert op_name in op_names
    for op_name in not_expected_op_names:
        assert op_name not in op_names


@pytest.mark.parametrize(
    "likelihood, prior_kwargs, prior_n_vars",
    [
        (NegBinLikelihood, dict(concentration_prior=[1]), 1),
        (ZeroInfNegBinLikelihood, dict(concentration_prior=[1], zero_rate_prior=[1, 1]), 2),
        (NormalLikelihood, dict(sigma_prior=[1]), 1),
        (PoissonLikelihood, {}, 0),
        (GeneralizedPoissonLikelihood, dict(dispersion_prior=[-1, 1]), 1),
    ],
)
def test_likelihood_dims(likelihood, prior_kwargs, prior_n_vars):

    data = pd.DataFrame(dict(obs1=range(10), obs2=range(10)))

    # Vector likelihood
    coords = dict(obs=range(10))
    with pm.Model(coords=coords) as model:
        likelihood().make_observations(
            inputs=[],
            data=data,
            config=dict(
                likelihood=dict(
                    observed_features=["obs1"],
                    observed_dims=["obs"],
                    **prior_kwargs,
                )
            ),
        )

    assert len(model.free_RVs) == prior_n_vars
    for rv in model.free_RVs:
        tuple(rv.shape.eval()) == (0,)
    tuple(model.observed_RVs[0].shape.eval()) == (10,)

    # Single column likelihood
    coords = dict(obs=range(10), features=["obs1"])
    with pm.Model(coords=coords) as model:
        likelihood().make_observations(
            inputs=[],
            data=data,
            config=dict(
                likelihood=dict(
                    observed_features=["obs1"], observed_dims=["obs", "features"], **prior_kwargs
                )
            ),
        )

    assert len(model.free_RVs) == prior_n_vars
    for rv in model.free_RVs:
        tuple(rv.shape.eval()) == (1,)
    tuple(model.observed_RVs[0].shape.eval()) == (10, 1)

    # Double column likelihood
    coords = dict(obs=range(10), features=["obs1", "obs2"])
    with pm.Model(coords=coords) as model:
        likelihood().make_observations(
            inputs=[],
            data=data,
            config=dict(
                likelihood=dict(
                    observed_features=["obs1", "obs2"],
                    observed_dims=["obs", "features"],
                    **prior_kwargs,
                )
            ),
        )

    assert len(model.free_RVs) == prior_n_vars
    for rv in model.free_RVs:
        tuple(rv.shape.eval()) == (2,)
    tuple(model.observed_RVs[0].shape.eval()) == (10, 2)
