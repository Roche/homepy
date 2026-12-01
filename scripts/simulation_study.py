#!/usr/bin/env python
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

import argparse
import os

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr

import homepy
from homepy.xarray_utils import save_to_netcdf


def prepare_dataset(ndays, nweeks, ninds, niter=0, **kwargs):
    ndays = int(ndays)
    assert 1 <= ndays <= 7, "ndays must be an integer between 1 and 7"
    nweeks = int(nweeks)
    assert 2 <= nweeks <= 6, "nweeks must be an integer between 2 and 6"
    ninds = int(ninds)
    assert 2 <= ninds <= 10, "ninds must be an integer between 2 and 10"
    groups = ["control", "disease", "treated"]
    inds_per_group = [ninds] * len(groups)
    time_bins = np.linspace(0, ndays, 50 * ndays, endpoint=False)
    weeks = np.round(np.linspace(4, 36, nweeks))[:, None].astype(np.int64)
    control_mean = (
        1000 * (sum(1 / n * np.sin(time_bins * np.pi * n) for n in range(1, 2))) ** 6
    )

    short_modulation = 0.9 * np.sin(time_bins * 10 * np.pi)
    disease_deviation = 0.7 * (
        np.cos(time_bins * 10 * np.pi) - short_modulation
    ) * np.exp(-(weeks - 4) / 4) + short_modulation * (1 - np.exp(-(weeks - 4) / 4))
    long_term_modulation = 1 - (weeks - 4) * 0.5 / 32
    disease_long_term_modulation = 1 - (weeks - 4) * 0.8 / 32

    mu_A = (
        control_mean * np.sin(time_bins * 10 * np.pi) + control_mean
    ) * long_term_modulation
    mu_B = (
        control_mean * disease_deviation + control_mean
    ) * disease_long_term_modulation
    mu_C = (control_mean * disease_deviation + control_mean) * long_term_modulation

    random_seed = kwargs.get("random_seed", 42) + niter
    rng = np.random.default_rng(random_seed)
    K = np.exp(-0.5 * ((time_bins[..., None] - time_bins[..., None, :]) / 0.1) ** 2)

    mu_inds = rng.multivariate_normal(
        np.zeros(len(K)), K, size=(np.sum(inds_per_group), len(weeks))
    )

    mu = np.zeros((np.sum(inds_per_group), len(weeks), len(time_bins)))
    group_labels = np.empty(
        (np.sum(inds_per_group), len(weeks), len(time_bins)), dtype="U7"
    )
    c = 0
    for group, mu_group, n in zip(groups, [mu_A, mu_B, mu_C], inds_per_group):
        mu[c : c + n] = np.maximum(0, mu_group + mu_inds[c : c + n])
        group_labels[c : c + n] = group
        c += n

    inds = np.tile(np.arange(mu.shape[0])[:, None, None], (1,) + mu.shape[1:])
    n = 1.2
    activity = rng.negative_binomial(n=n, p=n / (n + mu))

    activity, weeks, time_bins = np.broadcast_arrays(activity, weeks, time_bins)
    time_in_weeks = weeks + time_bins / 7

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
                1: {"prior_kwargs": {"sigma": 0.3}, "learnable": True}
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
                1: {"prior_kwargs": {"sigma": 0.01}, "learnable": True}
            },
        ),
        "gp": dict(
            nested_hierarchies=["group", "week", "individual"],
            name_prefix="gp",
            level_scale_kwargs={
                1: {"prior_kwargs": {"sigma": 1}, "learnable": True},
                2: {"prior_kwargs": {"sigma": 1}, "learnable": True},
                3: {"prior_kwargs": {"sigma": 1}, "learnable": True},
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
    return model


def fit_model(model, sample_gpu=False, niter=0, **kwargs):
    if not sample_gpu:
        options = dict(
            init="jitter+adapt_diag_grad",
            target_accept=0.9,
            random_seed=42,
            cores=1,
        )
    else:
        options = dict()
    options.update(kwargs)
    options.setdefault("chains", 4)
    options.setdefault("tune", 2000)
    options.setdefault("draws", 2000)
    options["random_seed"] = options.get("random_seed", 42) + niter
    idata = model.fit(sample_gpu=sample_gpu, **options)
    return idata


def expected_observations(model, idata):
    expected_observations = model.expected_observations(
        idata,
        random_effects=["individual"],
        long_term_column="week",
        time_bins_column="bins",
        progress_bar=True,
    )
    return expected_observations


def main(
    ndays,
    nweeks,
    ninds,
    sample_gpu=False,
    savedir=None,
    create=False,
    niter=0,
    **kwargs,
):
    if savedir is None:
        savedir = "."
    savedir = os.path.abspath(savedir)
    if not os.path.exists(savedir):
        if not create:
            raise ValueError(
                "Supplied savedir does not exist. To create it, you must run this function with "
                "create=True"
            )
        os.makedirs(savedir, exist_ok=True)
    if not os.path.isdir(savedir):
        raise ValueError(f"Supplied savedir {savedir} is not a valid directory")
    print("Preparing dataset")
    theoretical, df = prepare_dataset(ndays, nweeks, ninds, niter=niter, **kwargs)
    print(f"Number of observations: {len(df)}")
    print("Creating model")
    model = create_model(df)
    print("Fitting model")
    idata = fit_model(model, sample_gpu=sample_gpu, niter=niter, **kwargs)
    print("Computing expected observations")
    _eo = expected_observations(model, idata)
    print("Writing to disk")
    save_to_netcdf(
        _eo,
        os.path.join(
            savedir, f"expected_observations_{ndays}_{nweeks}_{ninds}_{niter}.nc"
        ),
    )

    theoretical.to_netcdf(
        os.path.join(
            savedir, f"theoretical_observations_{ndays}_{nweeks}_{ninds}_{niter}.nc"
        )
    )
    print("Computing summaries")
    eo = _eo.sel(random_effect="within").unstack("sample").y
    ed_control = eo.sel(group="control") - eo.sel(group="disease")
    ed_treated = eo.sel(group="treated") - eo.sel(group="disease")
    _eo_unstacked = _eo.unstack("sample")
    rhat = az.rhat(_eo_unstacked)
    ess = az.ess(_eo_unstacked)
    mcse = az.mcse(_eo_unstacked)
    convergence_stats = xr.Dataset(
        {
            "diverging": idata.sample_stats.diverging,
            "rhat": rhat.y,
            "ess": ess.y,
            "mcse": mcse.y,
        },
    )
    med_rel_control = ed_control.mean("bins") / ed_control.std("bins")
    med_rel_treated = ed_treated.mean("bins") / ed_treated.std("bins")
    theo_ed_control = theoretical.sel(group="control") - theoretical.sel(
        group="disease"
    )
    theo_ed_treated = theoretical.sel(group="treated") - theoretical.sel(
        group="disease"
    )
    std_control = theo_ed_control.std("bins")
    std_treated = theo_ed_treated.std("bins")  # This will be zero for the early stages!
    theo_med_rel_control = xr.where(
        std_control == 0,
        0.0,
        theo_ed_control.mean("bins") / theo_ed_control.std("bins"),
    )
    theo_med_rel_treated = xr.where(
        std_treated == 0,
        0.0,
        theo_ed_treated.mean("bins") / theo_ed_treated.std("bins"),
    )
    effect_size_bias_control = med_rel_control - theo_med_rel_control
    effect_size_bias_treated = med_rel_treated - theo_med_rel_treated
    effect_size_bias = xr.concat(
        [
            effect_size_bias_control.expand_dims({"group": ["control"]}),
            effect_size_bias_treated.expand_dims({"group": ["treated"]}),
        ],
        dim="group",
    )

    print("Writing to disk")
    save_to_netcdf(
        convergence_stats,
        os.path.join(savedir, f"convergence_stats_{ndays}_{nweeks}_{ninds}_{niter}.nc"),
    )
    effect_size_bias.to_netcdf(
        os.path.join(savedir, f"effect_size_bias_{ndays}_{nweeks}_{ninds}_{niter}.nc")
    )


def process_fit_kwargs(args):
    def process_value(value):
        if value.isnumeric():
            return int(value)
        elif value.lower() in ["true", "false"]:
            return value.lower() == "true"
        else:
            return value

    kwargs = {}
    for arg in args:
        key, value = arg.lstrip("-").split("=")
        kwargs[key] = process_value(value)
    return kwargs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        epilog=(
            "extra optional arguments:\n"
            "You can override any other keyword arguments of Model.fit().\n"
            "To do so, you must pass an argument name and value pair as "
            "--argname=argvalue.\n"
            "For example adding --draws=100 --tune=2 --progressbar=False "
            "will pass the options draws=100, tune=2 and progressbar=False to the "
            "fit method.\n"
            "It is important to note that the random_seed keyword argument is "
            "used both in Model.fit() and to prepare the observational dataset."
        )
    )
    parser.add_argument(
        "--niter",
        help=(
            "Iteration number. Used for file naming, and random seeding the synthetic observation "
            "and the fit initial point. (default 0)"
        ),
        type=int,
        default=0,
    )
    parser.add_argument(
        "--ndays", help="Number of days (default 2)", type=int, default=2
    )
    parser.add_argument(
        "--nweeks", help="Number of weeks (default 2)", type=int, default=2
    )
    parser.add_argument(
        "--ninds",
        help="Number of individuals per group (default 2)",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--sample_gpu",
        help="Use the GPU for inference (True or False) (default False)",
        type=lambda x: x.lower() == "true",
        default=False,
    )
    parser.add_argument(
        "--savedir",
        help="Specify the directory where the results should be saved (default cwd)",
        default=None,
    )
    parser.add_argument(
        "--create",
        help="Whether to create the savedir if it does not exist (default False)",
        type=lambda x: x.lower() == "true",
        default=False,
    )
    args, rest = parser.parse_known_args()
    kwargs = process_fit_kwargs(rest)
    main(
        args.ndays,
        args.nweeks,
        args.ninds,
        sample_gpu=args.sample_gpu,
        savedir=args.savedir,
        create=args.create,
        niter=args.niter,
        **kwargs,
    )
