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
import pymc as pm
import pytest
import scipy.stats

from pymc.logprob.utils import ParameterValueError
from pytensor import tensor as pt
from homepy.blocks.distributions import (
    BallTransform,
    GeneralizedPoisson,
    HyperballUniform,
    ballBackwardOp,
    ballTransform,
)
from pymc.testing import (
    BaseTestDistributionRandom,
    Domain,
    Rplus,
    assert_support_point_is_expected,
    discrete_random_tester,
)


def _get_hyperball_uniform_test_value(**dist_kwargs):
    test_dist = HyperballUniform.dist(**dist_kwargs)
    return pm.draw(test_dist)


class TestBallTransform:
    @pytest.mark.parametrize("mode", ("FAST_RUN", "JAX"))
    def test_bijection(self, mode):
        value = pt.vector("value")
        forward_fn = pytensor.function([value], ballTransform.forward(value), mode=mode)
        backward_fn = pytensor.function([value], ballTransform.backward(value), mode=mode)

        test_value = _get_hyperball_uniform_test_value(dim=3, alpha=1.0)
        np.all(np.isclose(backward_fn(forward_fn(test_value)), test_value))

        # Test backward projection brings values inside the sphere
        assert np.sum(backward_fn(np.full((5,), -5) ** 2)) < np.sqrt(5)

    def test_log_jac_det(self):
        value = pt.vector("value")
        log_jac_det = ballTransform.log_jac_det(value)

        phi_inv = ballTransform.backward(value)
        log_jac_det_ref = pt.log(pt.abs(pt.linalg.det(pt.jacobian(phi_inv, value))))

        test_value = _get_hyperball_uniform_test_value(dim=4, alpha=1.0)
        assert np.isclose(
            log_jac_det.eval({value: test_value}),
            log_jac_det_ref.eval({value: test_value}),
        )

    def test_log_jac_det_zeros(self):
        value = pt.vector("value")
        log_jac_det = ballTransform.log_jac_det(value)
        assert log_jac_det.eval({value: [0, 0, 0]}) == 0

    def test_ball_backward_op(self):
        pytensor.gradient.verify_grad(
            fun=ballBackwardOp,
            pt=(_get_hyperball_uniform_test_value(dim=5, alpha=0.9),),
            rng=np.random.RandomState(),
        )


class TestHyperballUniform:
    @pytest.mark.parametrize("batch_size", ((), (1,), (5,)))
    @pytest.mark.parametrize("dim", (3, 4))
    @pytest.mark.parametrize("alpha", (0.1, 10.0))
    def test_initial_point(self, alpha, dim, batch_size):
        shape = (*batch_size, dim)
        with pm.Model() as model:
            x = HyperballUniform("x", dim=dim, alpha=alpha, shape=shape, transform=None)

        ip = model.initial_point()
        assert ip["x"].shape == shape
        # Inferred shape
        assert tuple(x.shape.eval()) == shape
        assert np.allclose(ip["x"], np.full(shape, 0.5 / np.sqrt(dim)))

        # Check logp is finite at initial point, it would raise `SamplingError` otherwise
        model.check_start_vals(ip)

    def test_initial_point_transformed(self):
        with pm.Model() as model:
            x0 = HyperballUniform("x0", dim=3, alpha=0.1)
            x1 = HyperballUniform("x1", dim=4, alpha=1.0)
            x2 = HyperballUniform("x2", dim=5, alpha=10.0)

        assert isinstance(model.rvs_to_values[x0].tag.transform, BallTransform)

        # Check logp is finite at initial point, it would raise `SamplingError` otherwise
        ip = model.initial_point()
        model.check_start_vals(ip)

    @pytest.mark.parametrize("batch_size", ((), (1,), (5,)))
    @pytest.mark.parametrize("dim", (2, 3))
    def test_logp_basic(self, dim, batch_size):
        shape = (*batch_size, dim)
        with pm.Model() as model:
            alpha = pm.Flat("alpha")
            x = HyperballUniform("x", dim=dim, alpha=alpha, shape=shape, transform=None)
        logp_fn_ = model.compile_logp(vars=[x], sum=False)
        logp_fn = lambda point: logp_fn_(point)[0]

        # assert shape
        logp_fn(dict(alpha=1.0, x=np.full(shape, 0.1))).shape == batch_size

        # uniform
        alpha = 1.0
        assert np.allclose(
            logp_fn(dict(alpha=alpha, x=np.full(shape, 0.1))),
            logp_fn(dict(alpha=alpha, x=np.full(shape, 0.5))),
        )

        # higher mass towards the shell
        alpha = 0.1
        assert np.all(
            logp_fn(dict(alpha=alpha, x=np.full(shape, 0.1)))
            < logp_fn(dict(alpha=alpha, x=np.full(shape, 0.5)))
        )

        # higher mass towards the center
        alpha = 10.0
        assert np.all(
            logp_fn(dict(alpha=alpha, x=np.full(shape, 0.1)))
            > logp_fn(dict(alpha=alpha, x=np.full(shape, 0.5)))
        )

        # test boundary
        boundary = 1 / np.sqrt(dim)
        assert np.all(np.isfinite(logp_fn(dict(alpha=1.0, x=np.full(shape, boundary - 0.1)))))
        assert np.all(np.isneginf(logp_fn(dict(alpha=1.0, x=np.full(shape, boundary + 0.1)))))

    @pytest.mark.parametrize(
        "dim, alpha, point, expected_logp",
        [
            (2, 0.1, np.array([-0.43787665, 0.82363486]), -2.1620104961079973),
            (2, 1.0, np.array([-0.07691955, 0.72609443]), -2.2894597716988003),
            (2, 10.0, np.array([0.63016256, -0.18112308]), -9.58241261257507),
            (3, 0.1, np.array([0.66897561, 0.04549007, -0.66438727]), -3.2064184724169613),
            (3, 1.0, np.array([-0.9038127, -0.39218855, -0.13102362]), -3.1495067870752815),
            (3, 10.0, np.array([-0.50745364, 0.6568083, 0.4187433]), -23.832687085592728),
        ],
    )
    def test_logp_precomputed(self, dim, alpha, point, expected_logp):
        # Some logp values were precomputed, to ensure they don't accidentally change.
        # These values have not been independently confirmed to be correct!
        with pm.Model() as model:
            x = HyperballUniform("x", dim=dim, alpha=alpha, transform=None)
        logp_fn = model.compile_logp()
        assert np.isclose(logp_fn(dict(x=point)), expected_logp)

    @pytest.mark.parametrize("batch_size", ((), (1,), (5,)))
    @pytest.mark.parametrize("dim", (3, 4))
    def test_random(self, dim, batch_size):
        shape = (*batch_size, dim)
        with pm.Model() as model:
            x0 = HyperballUniform("x0", dim=dim, alpha=0.1, shape=shape, transform=None)
            x1 = HyperballUniform("x1", dim=dim, alpha=1.0, shape=shape, transform=None)
            x2 = HyperballUniform("x2", dim=dim, alpha=10.0, shape=shape, transform=None)

            extra_kwargs = dict(return_inferencedata=False)
            prior = pm.sample_prior_predictive(draws=1000, **extra_kwargs)
        assert prior["x0"].shape == (1000,) + shape
        for i in range(3):
            assert np.all(np.abs(prior[f"x{i}"].mean(0)) < 0.1)
            assert np.all(prior[f"x{i}"].min(0) >= -1)
            assert np.all(prior[f"x{i}"].max(0) <= 1)
        assert prior["x0"].min() < prior["x2"].min()
        assert prior["x0"].max() > prior["x2"].max()

    @pytest.mark.xfail(reason="Logp samples poorly", strict=False)
    @pytest.mark.parametrize("alpha", (0.1, 1.0, 10.0))
    def test_logp_matches_random(self, alpha):
        dim = 3
        with pm.Model() as model:
            x = HyperballUniform("x", dim=dim, alpha=alpha)
            extra_kwargs = dict(return_inferencedata=False)
            ancestral = pm.sample_prior_predictive(draws=500, random_seed=42, **extra_kwargs)
            mcmc = pm.sample(
                draws=500, chains=1, init="adapt_full", random_seed=42, return_inferencedata=False
            )
        for i in range(dim):
            _, pvalue = scipy.stats.ks_2samp(ancestral["x"][:, i], mcmc["x"][:, i])
            assert pvalue > 0.001


class TestGeneralizedPoisson:
    class TestRandomVariable(BaseTestDistributionRandom):
        pymc_dist = GeneralizedPoisson
        pymc_dist_params = {"mu": 4.0, "lam": 1.0}
        expected_rv_op_params = {"mu": 4.0, "lam": 1.0}
        tests_to_run = [
            "check_pymc_params_match_rv_op",
            "check_rv_size",
        ]

        def test_random_matches_poisson(self):
            discrete_random_tester(
                dist=self.pymc_dist,
                paramdomains={"mu": Rplus, "lam": Domain([0], edges=(None, None))},
                ref_rand=lambda mu, lam, size: scipy.stats.poisson.rvs(mu, size=size),
            )

        @pytest.mark.parametrize("mu", (2.5, 20, 50))
        def test_random_lam_expected_moments(self, mu):
            lam = np.array([-0.9, -0.7, -0.2, 0, 0.2, 0.7, 0.9])
            dist = self.pymc_dist.dist(mu=mu, lam=lam, size=(10_000, len(lam)))
            draws = dist.eval()

            expected_mean = mu / (1 - lam)
            np.testing.assert_allclose(draws.mean(0), expected_mean, rtol=1e-1)

            expected_std = np.sqrt(mu / (1 - lam) ** 3)
            np.testing.assert_allclose(draws.std(0), expected_std, rtol=1e-1)

    def test_logp_matches_poisson(self):
        # We are only checking this distribution for lambda=0 where it's equivalent to Poisson.
        mu = pt.scalar("mu")
        lam = pt.scalar("lam")
        value = pt.vector("value")

        logp = pm.logp(GeneralizedPoisson.dist(mu, lam), value)
        logp_fn = pytensor.function([value, mu, lam], logp)

        test_value = np.array([0, 1, 2, 30])
        for test_mu in (0.01, 0.1, 0.9, 1, 1.5, 20, 100):
            np.testing.assert_allclose(
                logp_fn(test_value, test_mu, lam=0),
                scipy.stats.poisson.logpmf(test_value, test_mu),
            )

        # Check out-of-bounds values
        value = pt.scalar("value")
        logp = pm.logp(GeneralizedPoisson.dist(mu, lam), value)
        logp_fn = pytensor.function([value, mu, lam], logp)

        logp_fn(-1, mu=5, lam=0) == -np.inf
        logp_fn(9, mu=5, lam=-1) == -np.inf

        # Check mu/lam restrictions
        with pytest.raises(ParameterValueError):
            logp_fn(1, mu=1, lam=2)

        with pytest.raises(ParameterValueError):
            logp_fn(1, mu=0, lam=0)

        with pytest.raises(ParameterValueError):
            logp_fn(1, mu=1, lam=-1)

    def test_logp_lam_expected_moments(self):
        mu = 30
        lam = np.array([-0.9, -0.7, -0.2, 0, 0.2, 0.7, 0.9])
        with pm.Model():
            # We create separate dists, because the Metropolis sampler cannot find
            # a good single step size to accomodate all lambda values
            dist = [GeneralizedPoisson(f"x_{l}", mu=mu, lam=l) for l in lam]
            pm.Deterministic("x", pt.stack(dist))
            trace = pm.sample(return_inferencedata=False, chains=1, draws=10_000)

        expected_mean = mu / (1 - lam)
        np.testing.assert_allclose(trace["x"].mean(0), expected_mean, rtol=1e-1)

        expected_std = np.sqrt(mu / (1 - lam) ** 3)
        np.testing.assert_allclose(trace["x"].std(0), expected_std, rtol=1e-1)

    @pytest.mark.parametrize(
        "mu, lam, size, expected",
        [
            (50, [-0.6, 0, 0.6], None, np.floor(50 / (1 - np.array([-0.6, 0, 0.6])))),
            ([5, 50], -0.1, (4, 2), np.full((4, 2), np.floor(np.array([5, 50]) / 1.1))),
        ],
    )
    def test_moment(self, mu, lam, size, expected):
        with pm.Model() as model:
            GeneralizedPoisson("x", mu=mu, lam=lam, size=size)
        assert_support_point_is_expected(model, expected)
