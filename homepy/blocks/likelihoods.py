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

import pymc as pm
from pytensor import tensor as pt

from homepy.blocks.base import MethodNotImplementedError, ModelBlock
from homepy.blocks.distributions import GeneralizedPoisson

__all__ = [
    "NegBinLikelihood",
    "ZeroInfNegBinLikelihood",
    "NormalLikelihood",
    "PoissonLikelihood",
    "GeneralizedPoissonLikelihood",
]


def identity(x):
    return x


def get_link(link_function=None):
    if link_function is None:
        link = identity
    elif isinstance(link_function, str):
        try:
            link = getattr(pm.math, link_function)
        except AttributeError:
            try:
                link = getattr(pt, link_function)
            except AttributeError:
                link = getattr(pt.special, link_function)
    else:
        raise TypeError(
            f"Cannot understand supplied link function type {type(link_function)}."
        )
    return link


def get_dist_from_class_or_str(dist):
    if isinstance(dist, type) and issubclass(
        dist, pm.distributions.distribution.Distribution
    ):
        return dist

    if isinstance(dist, str):
        try:
            return getattr(pm, dist)
        except AttributeError:
            pass
    raise ValueError(f"Unknown distribution {dist}")


def get_args_or_kwargs_prior(prior):
    prior_args = ()
    prior_kwargs = {}
    if isinstance(prior, dict):
        prior_kwargs = prior
    elif prior is not None:
        prior_args = prior
    return prior_args, prior_kwargs


def parse_observed_features_and_dims(observed_features, observed_dims):
    if isinstance(observed_dims, str):
        observed_dims = (observed_dims,)
    elif not isinstance(observed_dims, tuple):
        observed_dims = tuple(observed_dims)

    feature_dims = observed_dims[1:]

    if len(feature_dims) > 1:
        raise ValueError(
            f"Too many observed_dims {observed_dims}, it should be at most "
            f"[observed_dim, feature_dim]"
        )

    if not feature_dims and (
        isinstance(observed_features, list) and len(observed_features) > 1
    ):
        raise ValueError(
            f"observed dims {observed_dims} must include the feature dims when there is "
            f"more than one observed feature {observed_features}"
        )

    # Feature dims was not provided so observed should be a vector, not a 1D column
    if not feature_dims and not isinstance(observed_features, str):
        (observed_features,) = observed_features

    # Feature dims was provided, so observed should be at least a 1D column, not a vector
    elif feature_dims and isinstance(observed_features, str):
        observed_features = [observed_features]

    return observed_features, observed_dims, feature_dims or None


class LikelihoodBlock(ModelBlock):
    default_config_key = "likelihood"

    def make_observations(self, inputs, *, data=None, config=None):
        latent_mu = self.sum_reduce_inputs(inputs)
        conf = self.read_config(config)
        self.build_observed_rv(data, latent_mu, **conf)

    def build_observed_rv(data, **kwargs):
        raise MethodNotImplementedError


class NegBinLikelihood(LikelihoodBlock):
    """Negative Binomial Likelihood

    The config dictionary for this block accepts the following parameters

        observed_features: str or sequence of str
            Column names of the observed features that are being modeled.
        observed_dims: str or sequence of str
            Dimension names for the observed features. If two features ["A", "B"]
            are measured in each row, one can write
            `coords={"index": data.index, feature": ["A", "B"]}` and
            `observed_dims = ["index", "feature"]`.
        link_function: str or None, defaults to "exp"
            Name of the Aesara or PyMC math function that transforms the latent
            expectation into the mean of the likelihood. If None, the latent
            expectation is used directly.
        concentration_dist: str, defaults to "Exponential"
            Name of the PyMC distribution used as the concentration prior for the
            likelihood.
        concentration_name: str, defaluts to "concentration"
            Name of the concentration prior variable.
        concentration_prior: sequence of num or dict[str, num], defaults to ()
            Arguments for the concentration prior distribution. Consult the PyMC
            documentation for the chosen concentration_dist for details.
        rv_name: str, defaluts to "y"
            Name of the likeilhood variable.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "likelihood": {
                "observed_features": ["featureA", "featureB"],
                "observed_dims": ["observation", "feature"],
                "link_function": "exp",
                "concentration_dist": "Exponential",
                "concentration_name": "concentration",
                "concentration_prior": {"lam": 1},
                "rv_name": "y",
            },
        }

        blocks_config = {
            ...
            "likelihood": NegBinLikelihood,
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    def build_observed_rv(
        self,
        data,
        latent_mu,
        observed_features,
        observed_dims,
        link_function="exp",
        concentration_dist="Exponential",
        concentration_name="concentration",
        concentration_prior=None,
        rv_name="y",
    ):
        link = get_link(link_function)
        mu = link(latent_mu)
        observed_features, observed_dims, feature_dims = (
            parse_observed_features_and_dims(observed_features, observed_dims)
        )

        concentration_dist = get_dist_from_class_or_str(concentration_dist)
        concentration_prior_args, concentration_prior_kwargs = get_args_or_kwargs_prior(
            concentration_prior
        )
        n = concentration_dist(
            concentration_name,
            *concentration_prior_args,
            **concentration_prior_kwargs,
            dims=feature_dims,
        )

        pm.NegativeBinomial(
            rv_name, mu=mu, n=n, observed=data[observed_features], dims=observed_dims
        )


class ZeroInfNegBinLikelihood(LikelihoodBlock):
    """Zero Inflated Negative Binomial Likelihood

    The config dictionary for this block accepts the following parameters

        observed_features: str or sequence of str
            Column names of the observed features that are being modeled.
        observed_dims: str or sequence of str
            Dimension names for the observed features. If two features ["A", "B"]
            are measured in each row, one can write
            `coords={"index": data.index, feature": ["A", "B"]}` and
            `observed_dims = ["index", "feature"]`.
        link_function: str or None, defaults to "exp"
            Name of the Aesara or PyMC math function that transforms the latent
            expectation into the mean of the likelihood. If None, the latent
            expectation is used directly.
        concentration_dist: str, defaults to "Exponential"
            Name of the PyMC distribution used as the concentration prior for the
            likelihood.
        concentration_name: str, defaluts to "concentration"
            Name of the concentration prior variable.
        concentration_prior: sequence of num or dict[str, num], defaults to ()
            Arguments for the concentration prior distribution. Consult the PyMC
            documentation for the chosen concentration_dist for details.
        zero_rate_dist: str, defaults to "Beta"
            Name of the PyMC distribution used as the zero rate prior for the
            likelihood.
        zero_rate_name: str, defaluts to "zero_rate"
            Name of the zero rate prior variable.
        zero_rate_prior: sequence of num or dict[str, num], defaults to ()
            Arguments for the zero rate prior distribution. Consult the PyMC
            documentation for the chosen zero_rate_dist for details.
        rv_name: str, defaluts to "y"
            Name of the likeilhood variable.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "likelihood": {
                "observed_features": ["featureA", "featureB"],
                "observed_dims": ["observation", "feature"],
                "link_function": "exp",
                "concentration_dist": "Exponential",
                "concentration_name": "concentration",
                "concentration_prior": {"lam": 1},
                "zero_rate_dist": "Beta",
                "zero_rate_name": "zero_rate",
                "zero_rate_prior": {"alpha": 1, "beta": 1},
                "rv_name": "y",
            },
        }

        blocks_config = {
            ...
            "likelihood": ZeroInfNegBinLikelihood,
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    def build_observed_rv(
        self,
        data,
        latent_mu,
        observed_features,
        observed_dims,
        link_function="exp",
        concentration_dist="Exponential",
        concentration_name="concentration",
        concentration_prior=None,
        zero_rate_dist="Beta",
        zero_rate_name="zero_rate",
        zero_rate_prior=None,
        rv_name="y",
    ):
        link = get_link(link_function)
        mu = link(latent_mu)
        observed_features, observed_dims, feature_dims = (
            parse_observed_features_and_dims(observed_features, observed_dims)
        )

        concentration_dist = get_dist_from_class_or_str(concentration_dist)
        concentration_prior_args, concentration_prior_kwargs = get_args_or_kwargs_prior(
            concentration_prior
        )
        n = concentration_dist(
            concentration_name,
            *concentration_prior_args,
            **concentration_prior_kwargs,
            dims=feature_dims,
        )

        zero_rate_dist = get_dist_from_class_or_str(zero_rate_dist)
        zero_rate_prior_args, zero_rate_prior_kwargs = get_args_or_kwargs_prior(
            zero_rate_prior
        )
        zero_rate = zero_rate_dist(
            zero_rate_name,
            *zero_rate_prior_args,
            **zero_rate_prior_kwargs,
            dims=feature_dims,
        )

        pm.ZeroInflatedNegativeBinomial(
            rv_name,
            mu=mu,
            alpha=n,
            psi=1 - zero_rate,
            observed=data[observed_features],
            dims=observed_dims,
        )


class NormalLikelihood(LikelihoodBlock):
    """Normal Likelihood

    The config dictionary for this block accepts the following parameters

        observed_features: str or sequence of str
            Column names of the observed features that are being modeled.
        observed_dims: str or sequence of str
            Dimension names for the observed features. If two features ["A", "B"]
            are measured in each row, one can write
            `coords={"index": data.index, feature": ["A", "B"]}` and
            `observed_dims = ["index", "feature"]`.
        link_function: str or None, defaults to None
            Name of the Aesara or PyMC math function that transforms the latent
            expectation into the mean of the likelihood. If None, the latent
            expectation is used directly.
        sigma_dist: str, defaults to "Exponential"
            Name of the PyMC distribution used as the standard deviation prior for the
            likelihood.
        sigma_name: str, defaluts to "obs_noise"
            Name of the standard deviation prior variable.
        sigma_prior: sequence of num or dict[str, num], defaults to ()
            Arguments for the standard devtiation prior distribution. Consult the PyMC
            documentation for the chosen sigma_dist for details.
        rv_name: str, defaluts to "y"
            Name of the likeilhood variable.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "likelihood": {
                "observed_features": ["featureA", "featureB"],
                "observed_dims": ["observation", "feature"],
                "link_function": None,
                "sigma_dist": "Exponential",
                "sigma_name": "concentration",
                "sigma_prior": {"lam": 1},
                "rv_name": "y",
            },
        }

        blocks_config = {
            ...
            "likelihood": NormalLikelihood,
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    def build_observed_rv(
        self,
        data,
        latent_mu,
        observed_features,
        observed_dims,
        link_function=None,
        sigma_dist="Exponential",
        sigma_name="obs_noise",
        sigma_prior=None,
        rv_name="y",
    ):
        link = get_link(link_function)
        mu = link(latent_mu)
        observed_features, observed_dims, feature_dims = (
            parse_observed_features_and_dims(observed_features, observed_dims)
        )

        sigma_dist = get_dist_from_class_or_str(sigma_dist)
        sigma_prior_args, sigma_prior_kwargs = get_args_or_kwargs_prior(sigma_prior)
        sigma = sigma_dist(
            sigma_name, *sigma_prior_args, **sigma_prior_kwargs, dims=feature_dims
        )

        pm.Normal(
            rv_name,
            mu=mu,
            sigma=sigma,
            observed=data[observed_features],
            dims=observed_dims,
        )


class PoissonLikelihood(LikelihoodBlock):
    """Poisson Likelihood

    The config dictionary for this block accepts the following parameters

        observed_features: str or sequence of str
            Column names of the observed features that are being modeled.
        observed_dims: str or sequence of str
            Dimension names for the observed features. If two features ["A", "B"]
            are measured in each row, one can write
            `coords={"index": data.index, feature": ["A", "B"]}` and
            `observed_dims = ["index", "feature"]`.
        link_function: str or None, defaults to "exp"
            Name of the Aesara or PyMC math function that transforms the latent
            expectation into the mean of the likelihood. If None, the latent
            expectation is used directly.
        rv_name: str, defaluts to "y"
            Name of the likeilhood variable.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "likelihood": {
                "observed_features": [featureA", "featureB"],
                "observed_dims": ["observation", "feature"],
                "link_function": "exp",
                "rv_name": "y",
            },
        }

        blocks_config = {
            ...
            "likelihood": PoissonLikelihood,
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    def build_observed_rv(
        self,
        data,
        latent_mu,
        observed_features,
        observed_dims,
        link_function="exp",
        rv_name="y",
    ):
        link = get_link(link_function)
        mu = link(latent_mu)
        observed_features, observed_dims, feature_dims = (
            parse_observed_features_and_dims(observed_features, observed_dims)
        )

        pm.Poisson(rv_name, mu=mu, observed=data[observed_features], dims=observed_dims)


class GeneralizedPoissonLikelihood(LikelihoodBlock):
    """Generalized Poisson Likelihood

    The config dictionary for this block accepts the following parameters

        observed_features: str or sequence of str
            Column names of the observed features that are being modeled.
        observed_dims: str or sequence of str
            Dimension names for the observed features. If two features ["A", "B"]
            are measured in each row, one can write
            `coords={"index": data.index, feature": ["A", "B"]}` and
            `observed_dims = ["index", "feature"]`.
        link_function: str or None, defaults to "exp"
            Name of the Aesara or PyMC math function that transforms the latent
            expectation into the mean of the likelihood. If None, the latent
            expectation is used directly.
        dispersion_dist: str, defaults to "Uniform"
            Name of the PyMC distribution used as the dispersion prior for the likelihood.
        dispersion_name: str, defaluts to "dispersion"
            Name of the dispersion prior variable.
        dispersion_prior: sequence of num or dict[str, num], defaults to ()
            Arguments for the dispersion prior distribution. Consult the PyMC
            documentation for the chosen sigma_dist for details.
        rv_name: str, defaluts to "y"
            Name of the likeilhood variable.

    Examples
    --------
    .. code-block:: python
        config = {
            ...
            "likelihood": {
                "observed_features": ["featureA", "featureB"],
                "observed_dims": ["observation", "feature"],
                "link_function": "exp",
                "dispersion_dist": "Uniform",
                "dispersion_name": "dispersion",
                "dispersion_prior": {"lower": -1, "upper": 1},
                "rv_name": "y",
            },
        }

        blocks_config = {
            ...
            "likelihood": GeneralizedPoissonLikelihood,
        }

        model = Model(blocks_config, data=data, config=config, coords=coords)

    """

    def build_observed_rv(
        self,
        data,
        latent_mu,
        observed_features,
        observed_dims,
        link_function="exp",
        dispersion_dist="Uniform",
        dispersion_name="dispersion",
        dispersion_prior=None,
        rv_name="y",
    ):
        link = get_link(link_function)
        mu = link(latent_mu)
        observed_features, observed_dims, feature_dims = (
            parse_observed_features_and_dims(observed_features, observed_dims)
        )

        dispersion_dist = get_dist_from_class_or_str(dispersion_dist)
        dispersion_prior_args, dispersion_prior_kwargs = get_args_or_kwargs_prior(
            dispersion_prior
        )
        lam = dispersion_dist(
            dispersion_name,
            *dispersion_prior_args,
            **dispersion_prior_kwargs,
            dims=feature_dims,
        )

        GeneralizedPoisson(
            rv_name,
            mu=mu,
            lam=lam,
            observed=data[observed_features],
            dims=observed_dims,
        )
