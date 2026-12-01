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

import sys

import numpy as np
import pymc as pm
import xarray

from homepy.utils import (
    compute_scalar_log_likelihood,
    get_model_logp_function,
    number_free_parameters,
    number_observed_datapoints,
)


def BIC(idata, model):
    ### Xue, J., Luo, Y. and Liang, F., 2017. Average (E) BIC-like criteria for Bayesian model selection. Work Pap [Internet].

    n = number_observed_datapoints(model)
    params = number_free_parameters(model)
    lp = compute_scalar_log_likelihood(model, idata).mean()
    print(f"{n=}, {params=}, {lp=}", file=sys.stdout)
    BIC = -2 * lp + params * np.log(n)

    return BIC


def DIC(idata, model):
    """Calculate the deviance information criterion of the samples in trace from model.

    Read more theory here - in a paper by some of the leading authorities on Model Selection -
    dx.doi.org/10.1111/1467-9868.00353
    """
    if not isinstance(model, pm.Model):
        model = model.model

    logp_fn = get_model_logp_function(model)

    posterior = idata.posterior.dataset.stack(sample=("chain", "draw"))
    # The compiled function's explicit inputs are the model's free RVs, in order.
    # Its maker.inputs also lists implicit inputs (e.g. symbolic dim lengths),
    # which are not part of the posterior, so we index by free RV names instead.
    var_values = [posterior[rv.name] for rv in model.free_RVs]
    mean_var_values = [val.mean("sample") for val in var_values]

    mean_deviance = -2 * np.mean(
        [
            logp_fn(*(var_value.sel(sample=sample).values for var_value in var_values))
            for sample in posterior.sample
        ]
    )
    deviance_at_mean = -2 * logp_fn(*mean_var_values)

    return 2 * mean_deviance - deviance_at_mean


def ecdf_crps(
    observed: xarray.DataArray, predicted: xarray.DataArray
) -> xarray.DataArray:
    """Compute empirical CDF Continuous Ranked Probability Score.
    This is a measure of distributional goodness of fit of MCMC based forecasts

    Reference
    ---------
    Kruger, Lercha, Thorarinsdottir, Gneiting (2020)
    "Predictive Inference Based on Markov Chain Monte Carlo Output"
    https://arxiv.org/pdf/1608.06802.pdf Eq. 9 Page 11.
    """
    x = predicted.stack(samples=["chain", "draw"]).data
    # Samples is the last axis
    m = x.shape[-1]
    dims = [d for d in predicted.dims if d not in ["chain", "draw"]] + ["samples"]
    coords = {k: v for k, v in predicted.coords.items() if k not in ["chain", "draw"]}
    coords["samples"] = range(m)
    xm = xarray.DataArray(np.sort(x, axis=-1), dims=dims, coords=coords)
    return (
        2
        / m**2
        * (
            (xm - observed) * (m * xarray.where(observed < xm, 1, 0) - xm.samples - 0.5)
        ).sum("samples")
    )
