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
import arviz as az
import numpy as np
import pymc as pm
import pytest

from homepy.model_comparison import BIC, DIC, ecdf_crps
from scipy import integrate, stats


class TestComparisonStatistics:
    @classmethod
    def setup_class(cls):
        cls.n_observed = 10
        cls.n_params = cls.n_observed + 1  # 10 mus and 1 sigma
        cls.observed = np.arange(10)
        with pm.Model() as cls.model:
            mu = pm.Normal("mu", shape=cls.n_observed)
            sigma = pm.HalfNormal("sigma", 1)
            llike = pm.StudentT("llike", nu=4, mu=mu, sigma=sigma, observed=cls.observed)

    @pytest.mark.parametrize("chains", (1, 2))
    def test_bic(self, chains):
        rng = np.random.default_rng()

        draws = 20
        mu_trace_vals = [rng.uniform(-10, 10, size=(draws, self.n_observed)) for _ in range(chains)]
        sigma_trace_vals = [rng.uniform(0, 5, size=draws) for _ in range(chains)]

        # Make sure that variables order in trace do not matter!
        if chains == 1:
            posterior_dict = {
                "mu": mu_trace_vals,
                "sigma": sigma_trace_vals,
            }
        else:
            posterior_dict = {
                "sigma": sigma_trace_vals,
                "mu": mu_trace_vals,
            }

        trace = az.from_dict(
            {"posterior": {k: np.asarray(v) for k, v in posterior_dict.items()}}
        )

        mu_val = self.model.rvs_to_values[self.model["mu"]]
        sigma_val = self.model.rvs_to_values[self.model["sigma"]]
        llike_fn = pytensor.function([mu_val, sigma_val], self.model.logp(vars=[self.model["llike"]]))

        llike_mean = np.mean(
            [
                llike_fn(mu_trace_val, np.log(sigma_trace_val))
                for mu_trace_val, sigma_trace_val in zip(
                    np.concatenate(mu_trace_vals),
                    np.concatenate(sigma_trace_vals),
                )
            ]
        )

        expected_res = -2 * llike_mean + self.n_params * np.log(self.n_observed)
        assert np.isclose(BIC(trace, self.model), expected_res)

    @pytest.mark.parametrize("chains", (1, 2))
    def test_dic(self, chains):
        rng = np.random.default_rng()

        draws = 15
        mu_trace_vals = [rng.uniform(-10, 10, size=(draws, self.n_observed)) for _ in range(chains)]
        sigma_trace_vals = [rng.uniform(0, 5, size=draws) for _ in range(chains)]

        # Make sure that variables order in trace do not matter!
        if chains == 1:
            posterior_dict = {
                "mu": mu_trace_vals,
                "sigma": sigma_trace_vals,
            }
        else:
            posterior_dict = {
                "sigma": sigma_trace_vals,
                "mu": mu_trace_vals,
            }

        trace = az.from_dict(
            {"posterior": {k: np.asarray(v) for k, v in posterior_dict.items()}}
        )

        mu_val = self.model.rvs_to_values[self.model["mu"]]
        sigma_val = self.model.rvs_to_values[self.model["sigma"]]
        logp_fn = pytensor.function([mu_val, sigma_val], self.model.logp(jacobian=False))

        mean_deviance = -2 * np.mean(
            [
                logp_fn(mu_trace_val, np.log(sigma_trace_val))
                for mu_trace_val, sigma_trace_val in zip(
                    np.concatenate(mu_trace_vals),
                    np.concatenate(sigma_trace_vals),
                )
            ]
        )

        mu_trace_vals_mean = np.mean(np.concatenate(mu_trace_vals), axis=0)
        sigma_trace_vals_mean = np.mean(np.concatenate(sigma_trace_vals), axis=0)
        deviance_at_mean = -2 * logp_fn(mu_trace_vals_mean, np.log(sigma_trace_vals_mean))
        expected_res = 2 * mean_deviance - deviance_at_mean
        assert np.isclose(DIC(trace, self.model), expected_res)


class TestComparisonStatisticsWithDims:
    """Models with named dims have symbolic dim lengths among the compiled
    logp function's implicit inputs. BIC and DIC must not try to look those
    up in the posterior."""

    @classmethod
    def setup_class(cls):
        cls.n_observed = 10
        cls.observed = np.arange(cls.n_observed)
        with pm.Model(coords={"observation": range(cls.n_observed)}) as cls.model:
            mu = pm.Normal("mu", dims="observation")
            sigma = pm.HalfNormal("sigma", 1)
            pm.StudentT(
                "llike", nu=4, mu=mu, sigma=sigma, observed=cls.observed, dims="observation"
            )

    def test_bic_dic(self):
        rng = np.random.default_rng(1234)

        draws = 15
        trace = az.from_dict(
            {
                "posterior": {
                    "mu": rng.uniform(-10, 10, size=(2, draws, self.n_observed)),
                    "sigma": rng.uniform(0, 5, size=(2, draws)),
                }
            }
        )

        assert np.isfinite(BIC(trace, self.model))
        assert np.isfinite(DIC(trace, self.model))


def normal_crps_single_obs(mu, sigma, obs):
    """Closed form normal CRPS computed through numerical integration for a single observation"""
    norm_cdf = stats.norm.cdf
    return integrate.quad(lambda x: (norm_cdf(x, mu, sigma) - (x >= obs)) ** 2, -np.inf, np.inf)[0]


def normal_crps(mu, sigma, obs):
    """Closed form normal CRPS computed through numerical integration for multiple observations"""
    obs = np.atleast_1d(np.asarray(obs))
    mu = np.asarray(mu)
    if mu.ndim == 0:
        return np.mean([normal_crps_single_obs(mu, sigma, o) for o in obs])
    # There is a unique mu for each observation
    else:
        return np.mean([normal_crps_single_obs(m, sigma, o) for m, o in zip(mu, obs)])


def test_ecdf_crps():
    rng = np.random.default_rng(122)

    n = 5
    mu_true = 1
    sigma_true = 0.75
    obs = rng.normal(mu_true, sigma_true, size=n)

    with pm.Model(coords={"dim": range(n)}) as m:
        pm.Normal("perfect", mu=obs, sigma=0.1, dims="dim")
        pm.Normal("good", mu=mu_true, sigma=sigma_true, dims="dim")
        pm.Normal("bad1", mu=mu_true - 1, sigma=sigma_true, dims="dim")
        pm.Normal("bad2", mu=mu_true + 1, sigma=sigma_true, dims="dim")
        pm.Normal("awful", mu=mu_true + 1, sigma=0.1, dims="dim")
        pm.Normal("obs", mu=mu_true, sigma=sigma_true, dims="dim", observed=obs)

        idata = pm.sample_prior_predictive(random_seed=rng)

    obs_idata = idata.observed_data
    prior = idata.prior
    res_perfect = ecdf_crps(observed=obs_idata, predicted=prior["perfect"])["obs"].mean().data
    res_good = ecdf_crps(observed=obs_idata, predicted=prior["good"])["obs"].mean().data
    res_bad1 = ecdf_crps(observed=obs_idata, predicted=prior["bad1"])["obs"].mean().data
    res_bad2 = ecdf_crps(observed=obs_idata, predicted=prior["bad2"])["obs"].mean().data
    res_awful = ecdf_crps(observed=obs_idata, predicted=prior["awful"])["obs"].mean().data

    assert res_perfect < res_good < (res_bad1 + res_bad2) / 2 < res_awful

    res_perfect_expected = normal_crps(obs, 0.1, obs)
    res_good_expected = normal_crps(mu_true, sigma_true, obs)
    res_bad1_expected = normal_crps(mu_true - 1, sigma_true, obs)
    res_bad2_expected = normal_crps(mu_true + 1, sigma_true, obs)
    res_awful_expected = normal_crps(mu_true + 1, 0.1, obs)

    atol = 0.05
    assert np.isclose(res_perfect, res_perfect_expected, atol=atol)
    assert np.isclose(res_good, res_good_expected, atol=atol)
    assert np.isclose(res_bad1, res_bad1_expected, atol=atol)
    assert np.isclose(res_bad2, res_bad2_expected, atol=atol)
    assert np.isclose(res_awful, res_awful_expected, atol=atol)
