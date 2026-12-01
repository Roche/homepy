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
import re
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import simulation_study
import xarray as xr


@pytest.mark.parametrize("option", ("-h", "--help"))
def test_help(option):
    path = os.path.dirname(__file__)
    resp = subprocess.run(
        f"python {os.path.join(path, 'simulation_study.py')} {option}",
        shell=True,
        capture_output=True,
        text=True,
    )
    assert resp.returncode == 0
    assert not resp.stderr
    assert resp.stdout.startswith("usage: simulation_study.py [-h]")
    assert "[--niter NITER]" in resp.stdout
    assert "[--ndays NDAYS]" in resp.stdout
    assert "[--nweeks NWEEKS]" in resp.stdout
    assert "[--ninds NINDS]" in resp.stdout
    assert "[--sample_gpu SAMPLE_GPU]" in resp.stdout
    assert "[--savedir SAVEDIR]" in resp.stdout
    assert "[--create CREATE]" in resp.stdout

    script_help = resp.stdout.split("\n")
    ind1 = script_help.index("options:")
    ind2 = [
        i
        for i, v in enumerate(script_help)
        if v.startswith("extra optional arguments:")
    ][0]
    optional_arguments = "\n".join(script_help[ind1 + 1 : ind2]).split("-")
    for opt in optional_arguments:
        opt = re.sub(r"[\s]+", " ", opt)
        if opt.startswith("help"):
            assert "show this help message and exit" in opt
        if opt.startswith("niter"):
            assert (
                "Iteration number. Used for file naming, and random seeding the synthetic "
                "observation and the fit initial point. (default 0)"
            ) in opt
        if opt.startswith("ndays"):
            assert "Number of days (default 2)" in opt
        if opt.startswith("nweeks"):
            assert "Number of weeks (default 2)" in opt
        if opt.startswith("ninds"):
            assert "Number of individuals per group (default 2)" in opt
        if opt.startswith("sample_gpu"):
            assert "Use the GPU for inference (True or False) (default False)" in opt
        if opt.startswith("savedir"):
            assert (
                "Specify the directory where the results should be saved (default cwd)"
                in opt
            )
        if opt.startswith("create"):
            assert (
                "Whether to create the savedir if it does not exist (default False)"
                in opt
            )
    extra_optional_arguments = re.sub(r"[\s]+", " ", "\n".join(script_help[ind2:]))
    assert extra_optional_arguments.startswith(
        "extra optional arguments: "
        "You can override any other keyword arguments of Model.fit(). "
        "To do so, you must pass an argument name and value pair as "
        "--argname=argvalue. "
        "For example adding --draws=100 --tune=2 --progressbar=False "
        "will pass the options draws=100, tune=2 and progressbar=False to the "
        "fit method."
    )


def test_process_fit_kwargs():
    res = simulation_study.process_fit_kwargs(
        ["--draws=200", "--progressbar=True", "--hello=world"]
    )
    assert res == dict(
        draws=200,
        progressbar=True,
        hello="world",
    )


@pytest.fixture(scope="module", params=range(1, 2), ids=str)
def ndays_fix(request):
    return request.param


@pytest.fixture(scope="module", params=range(2, 3), ids=str)
def nweeks_fix(request):
    return request.param


@pytest.fixture(scope="module", params=range(2, 3), ids=str)
def ninds_fix(request):
    return request.param


@pytest.fixture(scope="module", params=range(0, 3), ids=str)
def niter_fix(request):
    return request.param


def test_prepare_dataset(ndays_fix, nweeks_fix, ninds_fix):
    theoretical, df = simulation_study.prepare_dataset(ndays_fix, nweeks_fix, ninds_fix)
    assert set(df.group.unique()) == {"control", "disease", "treated"}
    assert len(df.week.unique()) == nweeks_fix
    assert len(df.individual.unique()) == 3 * ninds_fix
    assert len(np.floor(df.bins).unique()) == ndays_fix
    assert len(df) == ndays_fix * ninds_fix * nweeks_fix * 50 * 3
    assert theoretical.shape == (3, nweeks_fix, 50 * ndays_fix)
    assert not np.any(np.isnan(df.activity) | np.isinf(df.activity))


mock_idata = xr.DataTree.from_dict(
    {
        "posterior": xr.Dataset(
            {
                "some_parameter": xr.DataArray(
                    [[0, 1]],
                    dims=["chain", "draw"],
                    coords={"chain": [0], "draw": range(2)},
                ),
            }
        ),
        "sample_stats": xr.Dataset(
            {
                "diverging": xr.DataArray(
                    [[0, 1]],
                    dims=["chain", "draw"],
                    coords={"chain": [0], "draw": range(2)},
                ),
            }
        ),
    }
)
mock_eo = xr.Dataset(
    dict(
        y=xr.DataArray(
            np.full((2, 6, 2, 100), 0.5),
            dims=["sample", "fixed_effect", "random_effect", "bins"],
            coords={
                "sample": pd.MultiIndex.from_product(
                    [[0], range(2)], names=["chain", "draw"]
                ),
                "fixed_effect": pd.MultiIndex.from_product(
                    [
                        ["control", "disease", "treated"],
                        np.round(np.linspace(4, 36, 2)).astype(np.int64),
                    ],
                    names=["group", "week"],
                ),
                "random_effect": ["within", "between"],
                "bins": np.linspace(0, 2, 50 * 2, endpoint=False),
            },
        )
    )
)

mock_rhat = mock_ess = mock_mcse = xr.Dataset(
    {"y": xr.DataArray([1], dims=["whatever"], coords={"whatever": ["bla"]})}
)


@pytest.fixture(scope="module", params=[True, False])
def sample_gpu(request):
    return request.param


@pytest.fixture(scope="module", params=["defaults", "existing_dir", "new_dir"])
def savedir_fix(request):
    tempdir = None
    try:
        if request.param == "defaults":
            yield None, os.getcwd(), False
        elif request.param == "existing_dir":
            tempdir = tempfile.mkdtemp()
            yield tempdir, tempdir, False
        else:
            tempdir = os.path.join(
                os.path.abspath(os.path.dirname(__file__)), "tempdir"
            )
            yield tempdir, tempdir, True
    finally:
        if tempdir is not None:
            os.rmdir(tempdir)


@patch("homepy.models.base.Model.fit", return_value=mock_idata)
@patch("homepy.models.base.Model.expected_observations", return_value=mock_eo)
@patch("arviz.rhat", return_value=mock_rhat)
@patch("arviz.ess", return_value=mock_ess)
@patch("arviz.mcse", return_value=mock_mcse)
@patch("simulation_study.save_to_netcdf")
def test_main(
    patched_save_to_netcdf,
    patched_mcse,
    patched_ess,
    patched_rhat,
    patched_eo,
    patched_fit,
    ndays_fix,
    nweeks_fix,
    ninds_fix,
    sample_gpu,
    savedir_fix,
    niter_fix,
):
    savedir, expected_savedir, create = savedir_fix
    with patch.object(
        xr.DataArray, "to_netcdf", return_value=None
    ) as patched_to_netcdf:
        simulation_study.main(
            ndays=ndays_fix,
            nweeks=nweeks_fix,
            ninds=ninds_fix,
            sample_gpu=sample_gpu,
            savedir=savedir,
            create=create,
            niter=niter_fix,
            draws=10,
            tune=10,
        )
    expected_fit_kwargs = dict(
        sample_gpu=sample_gpu,
        draws=10,
        tune=10,
        random_seed=42 + niter_fix,
        chains=4,
    )
    if not sample_gpu:
        expected_fit_kwargs["init"] = "jitter+adapt_diag_grad"
        expected_fit_kwargs["target_accept"] = 0.9
        expected_fit_kwargs["cores"] = 1
    patched_fit.assert_called_once_with(**expected_fit_kwargs)
    patched_eo.assert_called_once_with(
        mock_idata,
        random_effects=["individual"],
        long_term_column="week",
        time_bins_column="bins",
        progress_bar=True,
    )
    expected_eo_unstacked = mock_eo.unstack("sample")
    for patched_stat in (patched_rhat, patched_ess, patched_mcse):
        patched_stat.assert_called_once()
        stat_args, stat_kwargs = patched_stat.call_args
        assert stat_kwargs == dict()
        assert len(stat_args) == 1
        xr.testing.assert_identical(stat_args[0], expected_eo_unstacked)
    assert patched_save_to_netcdf.call_count == 2
    (eo_args, eo_kwargs), (args, kwargs) = patched_save_to_netcdf.call_args_list
    assert len(eo_args) == 2
    assert eo_kwargs == dict()
    assert eo_args[0] is mock_eo
    assert eo_args[1] == os.path.join(
        expected_savedir,
        f"expected_observations_{ndays_fix}_{nweeks_fix}_{ninds_fix}_{niter_fix}.nc",
    )
    assert len(args) == 2
    assert kwargs == dict()
    assert isinstance(args[0], xr.Dataset)
    assert args[1] == os.path.join(
        expected_savedir,
        f"convergence_stats_{ndays_fix}_{nweeks_fix}_{ninds_fix}_{niter_fix}.nc",
    )

    assert patched_to_netcdf.call_count == 2

    (th_args, th_kwargs), (args, kwargs) = patched_to_netcdf.call_args_list
    assert len(th_args) == 1
    assert th_kwargs == dict()
    assert th_args[0] == os.path.join(
        expected_savedir,
        f"theoretical_observations_{ndays_fix}_{nweeks_fix}_{ninds_fix}_{niter_fix}.nc",
    )
    assert len(args) == 1
    assert kwargs == dict()
    assert args[0] == os.path.join(
        expected_savedir,
        f"effect_size_bias_{ndays_fix}_{nweeks_fix}_{ninds_fix}_{niter_fix}.nc",
    )
