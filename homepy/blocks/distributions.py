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

import numpy as np
import pymc as pm

# assert_negative_support was removed in PyMC v5, we use Assert directly
from pymc.distributions.dist_math import check_parameters, factln, logpow
from pymc.distributions.shape_utils import rv_size_is_none
from pymc.distributions.transforms import Transform, _default_transform
from pymc.logprob.basic import _logprob
from pytensor import tensor as pt
from pytensor.graph.basic import Apply
from pytensor.graph.op import Op
from pytensor.raise_op import Assert
from pytensor.tensor.random.op import RandomVariable

__all__ = ["BallTransform", "ballTransform", "HyperballUniform", "GeneralizedPoisson"]


class BallBackwardOp(Op):
    def infer_shape(self, fgraph, node, shapes):
        return [shapes[0]]

    def make_node(self, x):
        x = pt.as_tensor_variable(x)
        return Apply(self, [x], [x.type()])

    def perform(self, node, inputs, outputs):
        (value,) = inputs
        (z,) = outputs
        radius = np.sqrt(np.sum(value**2, axis=-1, keepdims=True))
        z[0] = (
            np.where(radius < 1e-6, value, value / radius * np.arctan(radius))
            * 2
            / np.pi
        )

    def grad(self, inputs, gradients):
        (value,) = inputs
        (value_eval,) = gradients
        r = pt.sqrt(pt.sum(value**2, axis=-1, keepdims=True))
        xv = pt.sum(value * value_eval, axis=-1, keepdims=True)
        return [
            pt.switch(
                r < 1e-6,
                2 / np.pi * value_eval,
                (
                    2 * value * xv / (np.pi * r**2 * (1 + r**2))
                    - 2 * value * xv * pt.arctan(r) / (np.pi * r**3)
                    + 2 * pt.arctan(r) * value_eval / np.pi / r
                ),
            )
        ]


ballBackwardOp = BallBackwardOp()


class BallTransform(Transform):
    name = "ball"

    def backward(self, value, *inputs):
        return ballBackwardOp(value)

    def forward(self, value, *inputs):
        radius = pt.sqrt(pt.sum(value**2, axis=-1, keepdims=True))
        return pt.switch(
            pt.lt(radius, 1e-6),
            value * np.pi / 2,
            value / radius * pt.tan(radius * np.pi / 2),
        )

    def log_jac_det(self, value, *inputs):
        value = pt.as_tensor_variable(value)
        radius = pt.sqrt(pt.sum(value**2, axis=-1))
        r = radius[
            ..., None, None
        ]  # We add dimensions to ensure correct broadcasting in JAC
        # Guard against division by zero: the r == 0 branch is discarded by the
        # switch below, but backends like numba raise on non-finite det inputs
        r = pt.switch(pt.eq(r, 0), 1.0, r)
        xixj = value[..., :, None] * value[..., None, :]
        dij = pt.full(xixj.shape, pt.eye(value.shape[-1]))
        JAC = (
            2 * xixj / (np.pi * r**2 * (1 + r**2))
            - 2 * xixj * pt.arctan(r) / (np.pi * r**3)
            + 2 * pt.arctan(r) * dij / np.pi / r
        )
        return pt.switch(
            pt.eq(radius, 0), pt.zeros_like(radius), pt.log(pt.abs(pt.linalg.det(JAC)))
        )


ballTransform = BallTransform()


class HyperballUniformRV(RandomVariable):
    name = "hyperballUniform"
    signature = "(), () -> (i)"
    dtype = "floatX"
    _print_name = ("HyperballUniform", "\\operatorname{HyperballUniform}")

    def make_node(self, rng, size, dim, alpha):
        alpha = pt.as_tensor_variable(alpha)
        dim = pt.as_tensor_variable(pm.pytensorf.intX(dim))
        if dim.ndim > 0:
            raise ValueError("dim must be a scalar variable (ndim=0).")
        msg = "HyperballUniform dim parameter must be greater than 1"
        dim = Assert(msg)(dim, pt.gt(dim, 1))

        return super().make_node(rng, size, dim, alpha)

    @classmethod
    def rng_fn(cls, rng, dim, alpha, size):
        if size is None:
            size = ()
        dim = dim.flatten()[0]
        v = rng.normal(size=(*size, dim))
        W = rng.gamma(shape=alpha, scale=1, size=size)
        return v / np.sqrt(np.sum(v**2, axis=-1, keepdims=True) + W[..., None])

    def _supp_shape_from_params(self, dist_params, param_shapes=None, rep_param_idx=1):
        dim = dist_params[0].flatten()[0]
        return (dim,)


hyperballUniformRV = HyperballUniformRV()


class HyperballUniform(pm.distributions.Continuous):
    rv_op = hyperballUniformRV

    @classmethod
    def dist(cls, dim, alpha=1.0, no_assert: bool = False, **kwargs):
        if not no_assert:
            # Assert alpha > 0 (positive support)
            alpha = pt.as_tensor_variable(alpha)
            alpha = Assert("alpha must be positive")(alpha, pt.gt(alpha, 0))
        return super().dist([dim, alpha], **kwargs)

    @staticmethod
    def support_point(rv, size, dim, alpha):
        """Define the moment (initial point) for the RV"""
        dim = dim.flatten()[0]
        moment = pt.ones((dim,), dtype=rv.dtype) * 0.5 / pt.sqrt(dim)
        if not rv_size_is_none(size):
            moment_size = pt.concatenate([size, [dim]])
            moment = pt.full(moment_size, moment)
        return moment


@_default_transform.register(HyperballUniformRV)
def ball_transform(op, rv):
    return ballTransform


def log1mexp_numpy(x):
    return np.where(
        x < np.log(0.5),
        np.log1p(-np.exp(x)),
        np.log(-np.expm1(x)),
    )


@_logprob.register(HyperballUniformRV)
def logp(op, values, rng, size, dim, alpha, **kwargs):
    dim = dim.flatten()[0]
    value = values[0]
    norm = pt.sqrt(pt.sum(value**2, axis=-1))
    return check_parameters(
        (
            pt.gammaln(dim / 2 + alpha)
            - pt.gammaln(alpha)
            - dim * np.log(np.pi)  # 2*Gamma(1.5) = pi
            + (alpha - 1) * np.log(1 - norm)
        ),
        norm <= 1,
        alpha > 0,
        dim > 1,
    )


class GeneralizedPoissonRV(RandomVariable):
    name = "generalized_poisson"
    signature = "(), () -> ()"
    dtype = "int64"
    _print_name = ("GeneralizedPoisson", "\\operatorname{GeneralizedPoisson}")

    @classmethod
    def rng_fn(cls, rng, theta, lam, size):
        theta = np.asarray(theta)
        lam = np.asarray(lam)

        if size is not None:
            dist_size = size
        else:
            dist_size = np.broadcast_shapes(theta.shape, lam.shape)

        # A mix of 2 algorithms described by Famoye (1997) is used depending on
        # parameter values
        # 0: Inverse method, computed on the log scale. Used when lam <= 0.
        # 1: Branching method. Used when lambda > 0.
        x = np.empty(dist_size)
        idxs_mask = np.broadcast_to(lam < 0, dist_size)
        if np.any(idxs_mask):
            x[idxs_mask] = cls._inverse_rng_fn(
                rng, theta, lam, dist_size, idxs_mask=idxs_mask
            )[idxs_mask]
        idxs_mask = ~idxs_mask
        if np.any(idxs_mask):
            x[idxs_mask] = cls._branching_rng_fn(
                rng, theta, lam, dist_size, idxs_mask=idxs_mask
            )[idxs_mask]
        return x

    @classmethod
    def _inverse_rng_fn(cls, rng, theta, lam, dist_size, idxs_mask):
        log_u = np.log(rng.uniform(size=dist_size))
        pos_lam = lam > 0
        abs_log_lam = np.log(np.abs(lam))
        theta_m_lam = theta - lam
        log_s = -theta
        log_p = log_s.copy()
        x_ = 0
        x = np.zeros(dist_size)
        below_cutpoint = log_s < log_u
        with np.errstate(divide="ignore", invalid="ignore"):
            while np.any(below_cutpoint[idxs_mask]):
                x_ += 1
                x[below_cutpoint] += 1
                log_c = np.log(theta_m_lam + lam * x_)
                # Compute log(1 + lam / C)
                log1p_lam_m_C = np.where(
                    pos_lam,
                    np.log1p(np.exp(abs_log_lam - log_c)),
                    log1mexp_numpy(abs_log_lam - log_c),
                )
                log_p = log_c + log1p_lam_m_C * (x_ - 1) + log_p - np.log(x_) - lam
                log_s = np.logaddexp(log_s, log_p)
                below_cutpoint = log_s < log_u
        return x

    @classmethod
    def _branching_rng_fn(cls, rng, theta, lam, dist_size, idxs_mask):
        lam_ = np.abs(lam)  # This algorithm is only valid for positive lam
        y = rng.poisson(theta, size=dist_size)
        x = y.copy()
        higher_than_zero = y > 0
        while np.any(higher_than_zero[idxs_mask]):
            y = rng.poisson(lam_ * y)
            x[higher_than_zero] = x[higher_than_zero] + y[higher_than_zero]
            higher_than_zero = y > 0
        return x


generalized_poisson = GeneralizedPoissonRV()


class GeneralizedPoisson(pm.distributions.Discrete):
    R"""
    Generalized Poisson.

    Used to model count data that can be either overdispersed or underdispersed.
    Offers greater flexibility than the standard Poisson which assumes equidispersion,
    where the mean is equal to the variance.

    The pmf of this distribution is

    .. math:: f(x \mid \mu, \lambda) =
                  \frac{\mu (\mu + \lambda x)^{x-1} e^{-\mu - \lambda x}}{x!}

    ========  ======================================
    Support   :math:`x \in \mathbb{N}_0`
    Mean      :math:`\frac{\mu}{1 - \lambda}`
    Variance  :math:`\frac{\mu}{(1 - \lambda)^3}`
    ========  ======================================

    Parameters
    ----------
    mu : tensor_like of float
        Mean parameter (mu > 0).
    lam : tensor_like of float
        Dispersion parameter (max(-1, -mu/4) <= lam <= 1).

    Notes
    -----
    When lam = 0, the Generalized Poisson reduces to the standard Poisson with the same mu.
    When lam < 0, the mean is greater than the variance (underdispersion).
    When lam > 0, the mean is less than the variance (overdispersion).

    References
    ----------
    The PMF is taken from [1] and the random generator function is adapted from [2].

    .. [1] Consul, PoC, and Felix Famoye. "Generalized Poisson regression model."
       Communications in Statistics-Theory and Methods 21.1 (1992): 89-109.

    .. [2] Famoye, Felix. "Generalized Poisson random variate generation." American
       Journal of Mathematical and Management Sciences 17.3-4 (1997): 219-237.

    """

    rv_op = generalized_poisson

    @classmethod
    def dist(cls, mu, lam, **kwargs):
        mu = pt.as_tensor_variable(pm.floatX(mu))
        lam = pt.as_tensor_variable(pm.floatX(lam))
        return super().dist([mu, lam], **kwargs)

    def support_point(rv, size, mu, lam):
        mean = pt.floor(mu / (1 - lam))
        if not rv_size_is_none(size):
            mean = pt.full(size, mean)
        return mean

    def logp(value, mu, lam):
        r"""
        Calculate log-probability of Generalized Poisson distribution at specified value.

        Parameters
        ----------
        value: numeric
            Value(s) for which log-probability is calculated. If the log probabilities for multiple
            values are desired the values must be provided in a numpy array or Aesara tensor

        Returns
        -------
        TensorVariable
        """
        mu_lam_value = mu + lam * value
        logprob = (
            np.log(mu) + logpow(mu_lam_value, value - 1) - mu_lam_value - factln(value)
        )

        # Probability is 0 when value > m, where m is the largest positive integer for
        # which mu + m * lam > 0 (when lam < 0).
        logprob = pt.switch(
            pt.or_(
                mu_lam_value < 0,
                value < 0,
            ),
            -np.inf,
            logprob,
        )

        return check_parameters(
            logprob,
            0 < mu,
            pt.abs(lam) <= 1,
            (-mu / 4) <= lam,
            msg="0 < mu, max(-1, -mu/4)) <= lam <= 1",
        )
