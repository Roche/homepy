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


import logging

import homepy
import numpy as np
import pandas as pd
import xarray as xr

_logger = logging.getLogger(__name__)


def prepare_dataset():
    groups = ["control", "disease", "treated"]
    inds_per_group = [4, 5, 3]
    time_bins = np.linspace(0, 3, 150)
    weeks = np.arange(4, 37, 8)[:, None]
    control_mean = 1000 * (sum(1 / n * np.sin(time_bins * np.pi * n) for n in range(1, 2))) ** 6

    short_modulation = 0.9 * np.sin(time_bins * 10 * np.pi)
    disease_deviation = 0.7 * (np.cos(time_bins * 10 * np.pi) - short_modulation) * np.exp(
        -(weeks - 4) / 4
    ) + short_modulation * (1 - np.exp(-(weeks - 4) / 4))
    long_term_modulation = 1 - (weeks - 4) * 0.5 / 32
    disease_long_term_modulation = 1 - (weeks - 4) * 0.8 / 32

    mu_A = (control_mean * np.sin(time_bins * 10 * np.pi) + control_mean) * long_term_modulation
    mu_B = (control_mean * disease_deviation + control_mean) * disease_long_term_modulation
    mu_C = (control_mean * disease_deviation + control_mean) * long_term_modulation

    rng = np.random.default_rng(42)
    K = np.exp(-0.5 * ((time_bins[..., None] - time_bins[..., None, :]) / 0.1) ** 2)

    mu_inds = rng.multivariate_normal(
        np.zeros(len(K)), K, size=(np.sum(inds_per_group), len(weeks))
    )

    mu = np.zeros((np.sum(inds_per_group), len(weeks), len(time_bins)))
    group_labels = np.empty((np.sum(inds_per_group), len(weeks), len(time_bins)), dtype="U7")
    c = 0
    for group, mu_group, n in zip(groups, [mu_A, mu_B, mu_C], inds_per_group):
        mu[c : c + n] = np.maximum(0, mu_group + mu_inds[c : c + n])
        group_labels[c : c + n] = group
        c += n

    inds = np.tile(np.arange(mu.shape[0])[:, None, None], (1,) + mu.shape[1:])
    n = 1.2
    activity = rng.negative_binomial(n=n, p=n / (n + mu))

    activity, weeks, time_bins = np.broadcast_arrays(activity, weeks, time_bins)
    time_in_weeks = weeks - np.min(weeks) + time_bins / 7

    df = pd.concat(
        [
            pd.Series(group_labels.flatten(), name="group").to_frame(),
            pd.Series(inds.flatten(), name="individual").to_frame(),
            pd.Series(weeks.flatten(), name="week").to_frame(),
            pd.Series(time_bins.flatten(), name="bins").to_frame(),
            pd.Series(time_in_weeks.flatten(), name="time_in_weeks").to_frame(),
            pd.Series(activity.flatten(), name="activity").to_frame(),
        ],
        axis=1,
    )
    theoretical_expected_observations = xr.DataArray(
        np.array([mu_A, mu_B, mu_C]),
        dims=["group", "week", "bins"],
        coords=dict(group=groups, week=weeks[0, :, 0], bins=time_bins[0, 0]),
    )
    return theoretical_expected_observations, df


def create_model(df):
    _logger.info("Creating Model instance")
    coords = {"observation": df.index, "feature": ["activity"]}
    config = {
        "hierarchies": dict(
            nested_hierarchies=["group", "week", "individual"],
            time_columns=["bins"],
        ),
        "intercept": dict(
            nested_hierarchies=["group"],
            name_prefix="intercept",
            parametrization="non-centered",
            coef_dims=["feature"],
            prior_mu=np.log(
                300
            ),  # Prior mean of the hyper prior that pools coefficients across groups
            prior_mu_sigma=0.3,  # Prior standard deviation of the the hyper prior that pools coefficients across groups
            level_scale_kwargs={  # Scale that pools groups towards the population mean
                1: {"prior_kwargs": {"sigma": 0.3}}
            },
        ),
        "long_term_trend": dict(
            nested_hierarchies=["group"],
            name_prefix="long_term_slope",
            parametrization="non-centered",
            coef_dims=["feature"],
            time_column="time_in_weeks",
            prior_mu=0,  # Prior mean of the hyper prior that pools coefficients across groups
            prior_mu_sigma=0.01,  # Prior standard deviation of the the hyper prior that pools coefficients across groups
            level_scale_kwargs={  # Scale that pools groups towards the population mean
                1: {"prior_kwargs": {"sigma": 0.01}}
            },
        ),
        "gp": dict(
            nested_hierarchies=["group", "week", "individual"],
            name_prefix="gp",
            level_scale_kwargs={
                1: {"prior_kwargs": {"sigma": 1}},
                2: {"prior_kwargs": {"sigma": 1}},
                3: {"prior_kwargs": {"sigma": 1}},
            },
            level_kernel_kwargs={
                0: {"kernel": "0.1 * Periodic(1, period=1, ls=0.3)"},
                1: {"kernel": "0.1 * Periodic(1, period=1, ls=0.1)"},
                2: {"kernel": "0.1 * Periodic(1, period=1, ls=0.1)"},
                3: {"kernel": "0.1 * ExpQuad(1, ls=0.1)"},
            },
            parametrization="non-centered",
            coef_dims=["feature"],
            time_column="bins",
        ),
        "observed": dict(
            link_function="exp",
            concentration_dist="Exponential",
            concentration_name="concentration",
            concentration_prior=[1],
            rv_name="y",
            observed_features=coords["feature"],
            observed_dims=["observation", "feature"],
        ),
    }

    model = homepy.models.Model(
        blocks_config={
            "hierarchies": homepy.blocks.SortNestedHierarchies,
            "intercept": homepy.blocks.BaselineActivity,
            "long_term_trend": homepy.blocks.LinearLongTermTrend,
            "gp": homepy.blocks.WithinBlockGP,
            "observed": homepy.blocks.NegBinLikelihood,
        },
        data=df,
        config=config,
        coords=coords,
    )
    _logger.info("Model successfully created")
    return model


def sample_prior_predictive(model):
    _logger.info("Testing prior predictive sampling")
    pp = model.sample_prior_predictive()
    if any(np.any(np.logical_or(np.isnan(v), np.isinf(v))) for v in pp.prior.data_vars.values()):
        raise RuntimeError(
            "Prior predictive sampling failed. "
            "Some latent random variables generated invalid values."
        )
    if any(np.any(np.logical_or(v < 0, v >= 1e8)) for v in pp.prior_predictive.data_vars.values()):
        raise RuntimeError(
            "Prior predictive sampling failed. "
            "The observations a priori must be positive and lower than 1e8."
        )
    _logger.info("Prior predictive sampling finished without errors")
    return pp


def fit_model(model, sample_gpu=False):
    _logger.info("Testing model fit")
    if not sample_gpu:
        options = dict(
            init="jitter+adapt_diag_grad",
            target_accept=0.9,
            random_seed=42,
        )
    else:
        options = dict()
    idata = model.fit(sample_gpu=sample_gpu, **options)
    assert idata.sample_stats.diverging.sum() == 0, "The model fit ran into unexpected divergences"
    _logger.info("Model fit finished without errors")
    return idata


def sample_posterior_predictive(model, idata):
    _logger.info("Testing posterior predictive sampling")
    pp = model.sample_posterior_predictive(idata)
    _logger.info("Posterior predictive sampling finished without errors")
    return pp


def batched_sample_posterior_predictive(model, idata):
    _logger.info("Testing batched posterior predictive sampling")
    pp = model.batched_sample_posterior_predictive(idata, batch_size=50)
    pp.posterior_predictive["y"] = pp.posterior_predictive.y.compute(scheduler="single-threaded")
    _logger.info("Batched posterior predictive sampling finished without errors")
    return pp


def information_criteria(model, idata):
    _logger.info("Testing information criteria")
    bic = homepy.model_comparison.BIC(idata, model)
    assert bic > 7e4 and bic < 1e5
    dic = homepy.model_comparison.DIC(idata, model)
    assert dic > 7e4 and dic < 1e5
    _logger.info("Information criteria finished without errors")


def expected_observations(model, idata, theoretical):
    _logger.info("Testing expected observations")
    expected_observations = model.expected_observations(
        idata,
        random_effects=["individual"],
        long_term_column="week",
        time_bins_column="bins",
        progress_bar=True,
    )
    assert (
        expected_observations.y.sel(feature="activity", random_effect="within")
        .unstack("fixed_effect")
        .quantile(0.975, "sample")
        > theoretical
    ).mean() > 0.975
    assert (
        expected_observations.y.sel(feature="activity", random_effect="within")
        .unstack("fixed_effect")
        .quantile(0.025, "sample")
        > theoretical
    ).mean() > 0.025
    _logger.info("Expected observations finished without errors")
    return expected_observations


def main():
    _logger.info("Starting integration test")
    theoretical, df = prepare_dataset()
    model = create_model(df)
    sample_prior_predictive(model)
    idata = fit_model(model)
    information_criteria(model, idata)
    sample_posterior_predictive(model, idata)
    batched_sample_posterior_predictive(model, idata)
    ed = expected_observations(model, idata, theoretical)
    _logger.info("Succesfully completed integration test")


if __name__ == "__main__":
    handler = logging.StreamHandler()
    formatter = logging.Formatter("%(asctime)s - %(message)s")
    handler.setFormatter(formatter)
    _logger.addHandler(handler)
    _logger.setLevel(logging.INFO)
    main()
