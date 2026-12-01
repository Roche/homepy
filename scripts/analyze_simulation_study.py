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


import os
import pathlib
import re
import warnings
from collections import namedtuple

import arviz as az
import numpy as np
import pandas as pd
import xarray as xr
from fastprogress import progress_bar

from homepy.xarray_utils import read_from_netcdf

sim_spec = namedtuple("sim_spec", ["nweeks", "ndays", "ninds", "niter"])


def parse_simulation_files(path):
    pat = (
        r"effect_size_bias_(?P<ndays>\d+)_(?P<nweeks>\d+)_(?P<ninds>\d+)_(?P<niter>\d+)"
    )
    specs = {}
    base_path = pathlib.Path(path)
    for fname in os.listdir(base_path):
        if fname.startswith("effect_size_bias_"):
            f1 = base_path / fname
            f2 = base_path / f"convergence_stats_{fname[len('effect_size_bias_') :]}"
            f3 = (
                base_path / f"expected_observations_{fname[len('effect_size_bias_') :]}"
            )
            f4 = (
                base_path
                / f"theoretical_observations_{fname[len('effect_size_bias_') :]}"
            )
            try:
                assert f1.exists()
                assert f2.exists()
            except AssertionError:
                continue
            f3 = f3 if f3.exists() else None
            f4 = f4 if f4.exists() else None
            match = re.match(pat, fname)
            nweeks = int(match.group("nweeks"))
            ndays = int(match.group("ndays"))
            ninds = int(match.group("ninds"))
            niter = int(match.group("niter"))
            key = (nweeks, ndays, ninds)
            if key not in specs:
                specs[key] = {}
            specs[key][niter] = (f1, f2, f3, f4)
    specs = {
        k: {v: specs[k][v] for v in sorted(specs[k])} for k in sorted(specs.keys())
    }
    return specs


def join_simulation_results_across_iterations(specs):
    for spec, iter_files in progress_bar(specs.items()):
        niters = []
        biases = []
        divs = 0
        rhats = []
        esses = []
        mcses = []
        eo_biases = []
        for niter, (bias_file, conv_file, eo_file, th_file) in iter_files.items():
            bias = xr.open_dataarray(bias_file)
            conv = read_from_netcdf(conv_file)
            if eo_file is not None and th_file is not None:
                eo = read_from_netcdf(eo_file).unstack(["fixed_effect", "sample"])
                th = xr.open_dataarray(th_file)
                eo_bias = eo.sel(random_effect="within").y - th
                eo_biases.append(
                    eo_bias.isel(week=[0, -1])
                    .expand_dims({"niter": [niter]})
                    .rename(group="all_groups")
                )
            div = conv.diverging.astype("int").data.sum()
            rhat_max = (
                conv.rhat.max("bins")
                .unstack("fixed_effect")
                .transpose("week", "group", ...)
            )
            ess_min = (
                conv.ess.min("bins")
                .unstack("fixed_effect")
                .transpose("week", "group", ...)
            )
            mcse = az.mcse(bias)
            mcse = mcse[list(mcse.data_vars)[0]]
            niters.append(niter)
            biases.append(bias.isel(week=[0, -1]))
            divs += div
            rhats.append(rhat_max.isel(week=[0, -1]))
            esses.append(ess_min.isel(week=[0, -1]))
            mcses.append(mcse.isel(week=[0, -1]))
        niter_index = pd.Index(niters, dtype="int64", name="niter")
        reduced_dims = ["chain", "draw", "niter"]
        quant_biases = xr.concat(biases, dim=niter_index).quantile(
            q=[0.025, 0.16, 0.5, 0.84, 0.975], dim=reduced_dims
        )
        mean_biases = xr.concat(biases, dim=niter_index)
        mean_biases = xr.concat(
            [
                mean_biases.mean(dim=reduced_dims).expand_dims({"quant": ["mean"]}),
                mean_biases.std(dim=reduced_dims).expand_dims({"quant": ["std"]}),
            ],
            dim="quant",
        )
        rhats = xr.concat(rhats, dim=niter_index).max("niter")
        esses = xr.concat(esses, dim=niter_index).min("niter")
        mcses = xr.concat(mcses, dim=niter_index).mean("niter")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            eo_biases = xr.concat(eo_biases, dim="niter").quantile(
                q=[0.025, 0.16, 0.5, 0.84, 0.975], dim=reduced_dims
            )
        coords = dict(quant_biases.coords)
        coords.update(mean_biases.coords)
        coords.update(eo_biases.coords)
        yield (
            *spec,
            xr.Dataset(
                dict(
                    bias=quant_biases,
                    mean_bias=mean_biases,
                    eo_bias=eo_biases,
                    divergences=np.array(divs),
                    rhat=rhats,
                    ess=esses,
                    mcse=mcses,
                ),
                coords=coords,
            ),
        )


def join_simulation_results(path):
    specs = parse_simulation_files(path)
    datasets = {}
    for nweeks, ndays, ninds, ds in join_simulation_results_across_iterations(specs):
        if nweeks not in datasets:
            datasets[nweeks] = {}
        if ndays not in datasets[nweeks]:
            datasets[nweeks][ndays] = {}
        if ninds not in datasets[nweeks][ndays]:
            datasets[nweeks][ndays][ninds] = ds.expand_dims({"ninds": [ninds]})
    week_stack = []
    for nweeks, nest1 in datasets.items():
        day_stack = []
        for ndays, nest2 in nest1.items():
            day_stack.append(
                xr.concat(nest2.values(), dim="ninds").expand_dims({"ndays": [ndays]})
            )
        week_stack.append(
            xr.concat(day_stack, dim="ndays").expand_dims({"nweeks": [nweeks]})
        )
    return xr.concat(week_stack, dim="nweeks")


def main(path):
    base_path = pathlib.Path(path)
    results = join_simulation_results(base_path)
    results.to_netcdf(base_path / "results_summary.nc")


if __name__ == "__main__":
    main("simulation_study_results")
