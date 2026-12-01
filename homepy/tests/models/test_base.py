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


import json
import logging
import re

from functools import partial
from unittest.mock import MagicMock, patch

import pytensor
import arviz as az
import dask
import numpy as np
import pandas as pd
import pymc as pm
import pytest
import xarray as xr

from pytensor import tensor as pt
from homepy.blocks import (
    BaselineActivity,
    LinearLongTermTrend,
    ModelBlock,
    NegBinLikelihood,
    NormalLikelihood,
    SortNestedHierarchies,
    WithinBlockCorrelatedGP,
)
from homepy.models import Model
from homepy.models.base import _try_json_dumps
from pymc.sampling.forward import _build_constant_data
from homepy.tests.utils import fake_dataset
from matplotlib import pyplot as plt
from pymc import Model as pymc_model


class TestBlock(ModelBlock):
    default_config_key = "test"


_x = pt.dscalar(name="x")
_mock_function = pytensor.function([_x], pt.zeros_like(_x))


@patch.object(TestBlock, "make_observations")
@patch.object(TestBlock, "make_latent_rvs", return_value=(7, 8, 9))
@patch("homepy.models.base.NestedHierarchy", return_value=None)
@patch.object(Model, "get_nested_hierarchies", return_value=["level0", "level1"])
@patch.object(TestBlock, "preprocess_data", return_value=(4, 5, 6))
@patch.object(TestBlock, "__init__", return_value=None)
def test_model_init(
    init,
    preprocess_data,
    get_nested_hierarchies,
    NestedHierarchy,
    make_latent_rvs,
    make_observations,
):
    data = (1, 2, 3)
    preprocessed_data = (4, 5, 6)
    nested_hierarchies = ["level0", "level1"]
    inputs = (7, 8, 9)

    config = {"a": 0, "b": 1}
    model = Model(blocks_config={"test": TestBlock}, data=data, config=config, check_bounds=False)
    init.assert_called_once_with(data=data, config=config, config_key="test")
    preprocess_data.assert_called_once_with(data=data, config=config)
    get_nested_hierarchies.assert_called_once_with(data=preprocessed_data, config=config)
    NestedHierarchy.assert_called_once_with(preprocessed_data, nested_hierarchies)
    make_latent_rvs.assert_called_once_with(data=preprocessed_data, config=config)
    make_observations.assert_called_once_with([inputs], data=preprocessed_data, config=config)

    (model_block,) = model.blocks
    assert isinstance(model_block, TestBlock)
    assert isinstance(model.model, pymc_model)
    assert model.model.check_bounds == False


@patch("homepy.models.base.Model.get_var_names_to_resample", return_value=["a"])
@patch("homepy.models.base.NestedHierarchy", return_value=None)
@patch.object(Model, "get_nested_hierarchies", return_value=["level0", "level1"])
@patch(
    "pymc.sample_posterior_predictive",
    return_value=az.from_dict({"posterior_predictive": {"test": np.array([[1, 2, 3]])}}),
)
@patch(
    "pymc.sampling.jax.sample_numpyro_nuts",
    return_value=az.from_dict({"posterior": {"test": np.array([[1, 2, 3]])}}),
)
@patch(
    "pymc.sample",
    return_value=az.from_dict({"posterior": {"test": np.array([[1, 2, 3]])}}),
)
@patch(
    "pymc.sample_prior_predictive",
    return_value=az.from_dict({"prior": {"test": np.array([[1, 2, 3]])}}),
)
def test_model_pymc_sampling_functions(
    sample_prior_predictive,
    sample,
    sample_numpyro_nuts,
    sample_posterior_predictive,
    get_nested_hierarchies,
    NestedHierarchy,
    get_var_names_to_resample,
):
    config = {"a": 0, "b": 1}
    model = Model(
        blocks_config={"test": TestBlock},
        config=config,
    )

    args = (5,)

    # Prior predictive
    kwargs = dict(random_seed=42)
    idata = model.sample_prior_predictive(*args, **kwargs)
    assert idata.prior.attrs["config"] == json.dumps(config)
    sample_prior_predictive.assert_called_once_with(*args, **kwargs)

    # Sample
    kwargs = dict(chains=2)
    idata = model.fit(*args, sample_gpu=False, **kwargs)
    assert idata.posterior.attrs["config"] == json.dumps(config)
    sample.assert_called_once_with(
        *args, **kwargs, idata_kwargs={"log_likelihood": False}
    )

    # Sample numpyro_nuts
    idata = model.fit(*args, sample_gpu=True, **kwargs)
    assert idata.posterior.attrs["config"] == json.dumps(config)
    sample_numpyro_nuts.assert_called_once_with(
        *args,
        **kwargs,
        idata_kwargs={"log_likelihood": False},
        chain_method="vectorized",
        postprocessing_backend="cpu",
    )

    # Posterior predictive
    idata = model.sample_posterior_predictive(*args, **kwargs)
    assert idata.posterior_predictive.attrs["config"] == json.dumps(config)
    get_var_names_to_resample.assert_called_once_with(
        idata=args[0], resample_groups=None, var_names=None
    )
    sample_posterior_predictive.assert_called_once_with(
        *args, sample_vars=["a"], **kwargs
    )


@patch("homepy.models.base.NestedHierarchy", return_value=None)
@patch.object(Model, "get_nested_hierarchies", return_value=["level0", "level1"])
@patch.object(TestBlock, "make_plots", return_value="test_plots")
@patch.object(TestBlock, "make_summaries", return_value="test_summaries")
def test_model_make_plots_and_summaries(
    make_summaries, make_plots, get_nested_hierarchies, NestedHierarchy
):
    model = Model(blocks_config={"test": TestBlock}, config={}, check_bounds=False)
    idata = "idata"
    config = {"test": "test_config", "other_block": "other_config"}
    selected = {"test": "test_selected", "other_block": "other_selected"}

    # make_summaries
    summaries = model.make_summaries(
        idata,
        selected_summaries=selected,
        config=config,
    )
    make_summaries.assert_called_once_with(
        idata,
        selected_summaries="test_selected",
        config="test_config",
    )
    assert summaries["test"] == "test_summaries"

    # make_plots
    plots = model.make_plots(
        idata,
        selected_plots=selected,
        config=config,
    )
    make_plots.assert_called_once_with(
        idata,
        selected_plots="test_selected",
        config="test_config",
    )
    assert plots["test"] == "test_plots"


@pytest.fixture(scope="module")
def prediction_gp_model():
    prior_draws = 100
    observed_features = ["featureA", "featureB"]
    model = Model(
        {
            "gp": WithinBlockCorrelatedGP,
            "likelihood": NegBinLikelihood,
            "hierarchies": SortNestedHierarchies,
        },
        data=fake_dataset,
        config={
            "gp": {"nested_hierarchies": ["group", "cage", "ids"], "coef_dims": "feature"},
            "hierarchies": {"nested_hierarchies": ["group", "cage", "ids"]},
            "likelihood": {
                "rv_name": "test_rv",
                "concentration_prior": [1],
                "observed_dims": ["observation", "feature"],
                "observed_features": observed_features,
            },
        },
        coords={"observation": fake_dataset.index, "feature": observed_features},
    )
    idata = model.sample_prior_predictive(prior_draws)
    idata["posterior"] = idata.prior.dataset
    return model, idata, prior_draws, len(observed_features)


@pytest.fixture(scope="module")
def new_fake_dataset():
    dataset = pd.concat(
        [fake_dataset, fake_dataset.query("cage==9").assign(cage=99)],
        axis=0,
        ignore_index=True,
    )
    return dataset


@pytest.fixture(scope="module")
def prediction_gp_new_model(new_fake_dataset):
    prior_draws = 100
    observed_features = ["featureA", "featureB"]

    model = Model(
        {
            "gp": WithinBlockCorrelatedGP,
            "likelihood": NegBinLikelihood,
            "hierarchies": SortNestedHierarchies,
        },
        data=new_fake_dataset,
        config={
            "gp": {"nested_hierarchies": ["group", "cage", "ids"], "coef_dims": "feature"},
            "hierarchies": {"nested_hierarchies": ["group", "cage", "ids"]},
            "likelihood": {
                "rv_name": "test_rv",
                "concentration_prior": [1],
                "observed_dims": ["observation", "feature"],
                "observed_features": observed_features,
            },
        },
        coords={"observation": new_fake_dataset.index, "feature": observed_features},
    )
    idata = model.sample_prior_predictive(prior_draws)
    idata["posterior"] = idata.prior.dataset
    return model, idata, prior_draws, len(observed_features)


@pytest.fixture(scope="module")
def prediction_baseline_model():
    prior_draws = 100
    observed_features = ["featureA"]

    blocks_config = {
        "baseline_activity": BaselineActivity,
        "likelihood": NormalLikelihood,
        "hierarchies": SortNestedHierarchies,
    }

    config = {
        "hierarchies": {
            "nested_hierarchies": ["group", "cage", "ids"],
            "time_columns": ["week"],
        },
        "baseline_activity": {
            "nested_hierarchies": ["group", "cage", "ids"],
            "coef_dims": "feature",
        },
        "likelihood": {
            "rv_name": "y",
            "sigma_prior": [1],
            "observed_features": observed_features,
            "observed_dims": ["observation", "feature"],
        },
    }

    model = Model(
        blocks_config,
        data=fake_dataset,
        config=config,
        coords={"observation": fake_dataset.index, "feature": observed_features},
    )
    idata = model.sample_prior_predictive(prior_draws)
    idata["posterior"] = idata.prior.dataset
    return model, idata, prior_draws, len(observed_features)


@pytest.fixture(scope="module", params=["dask", "numpy"], ids=str)
def batched_prediction(request):
    return request.param == "dask"


@pytest.fixture(scope="module")
def prediction_model_ppsamples(batched_prediction, prediction_gp_model):
    model, idata, prior_draws, n_observed_features = prediction_gp_model
    if batched_prediction:
        batch_size = 50
        pp = model.batched_sample_posterior_predictive(idata, batch_size=batch_size)
        return model, n_observed_features, pp, batched_prediction
    else:
        pp = model.sample_posterior_predictive(idata, progressbar=False)
        return model, n_observed_features, pp, batched_prediction


@patch("homepy.models.base.compile_forward_sampling_function", return_value=(_mock_function, []))
@pytest.mark.parametrize("var_names", [None, ("test_rv", "gp_correlator")])
def test_model_batched_sample_posterior_predictive(
    mock_compile_forward_sampling_function,
    var_names,
    prediction_gp_model,
):
    batch_size = 50
    model, idata, prior_draws, n_observed_features = prediction_gp_model
    pp = model.batched_sample_posterior_predictive(
        idata, var_names=var_names, batch_size=batch_size
    )

    outputs_ = [
        model.model[var_name]
        for var_name in model.get_var_names_to_resample(idata, var_names=var_names)
    ]
    vars_in_trace_ = [model.model[var_name] for var_name in idata.posterior.data_vars]
    idata_coords = {key: v.data for key, v in idata.posterior.coords.items()}
    for group in ("observed_data", "constant_data"):
        if group in idata.children:
            idata_coords.update({key: v.data for key, v in idata[group].coords.items()})
    constant_data_ = _build_constant_data({}, idata_coords, model.model)
    mock_compile_forward_sampling_function.assert_called_once_with(
        outputs=outputs_,
        vars_in_trace=vars_in_trace_,
        basic_rvs=model.model.basic_RVs,
        constant_data=constant_data_,
        volatile_vars=set(outputs_),
        allow_input_downcast=True,
        accept_inplace=True,
    )

    assert isinstance(pp, xr.DataTree)
    assert "posterior_predictive" in pp

    samples = pp.posterior_predictive.test_rv
    assert isinstance(samples, xr.DataArray)
    assert isinstance(samples.data, dask.array.Array)
    assert samples.data.shape == (1, prior_draws, len(fake_dataset), n_observed_features)
    assert samples.data.chunksize == (1, batch_size, len(fake_dataset), n_observed_features)

    if var_names is None:
        return

    for var_name in var_names:
        if var_name == "test_rv":
            continue
        samples = pp.posterior_predictive[var_name]
        assert isinstance(samples, xr.DataArray)
        assert isinstance(samples.data, dask.array.Array)
        assert samples.data.shape == (1, prior_draws, *idata.posterior[var_name].shape[2:])
        assert samples.data.chunksize == (1, batch_size, *idata.posterior[var_name].shape[2:])


@patch("homepy.models.base.compile_forward_sampling_function", return_value=(_mock_function, []))
@pytest.mark.parametrize("var_names", [None, ("test_rv", "gp_correlator")])
def test_new_model_batched_sample_posterior_predictive(
    mock_compile_forward_sampling_function,
    var_names,
    prediction_gp_model,
    prediction_gp_new_model,
    new_fake_dataset,
):
    batch_size = 30
    _, idata, prior_draws, _ = prediction_gp_model
    new_model, _, _, new_n_observed_features = prediction_gp_new_model
    pp = new_model.batched_sample_posterior_predictive(
        idata, var_names=var_names, batch_size=batch_size
    )

    outputs_ = [
        new_model.model[var_name]
        for var_name in new_model.get_var_names_to_resample(idata, var_names=var_names)
    ]
    vars_in_trace_ = [new_model.model[var_name] for var_name in idata.posterior.data_vars]
    idata_coords = {key: v.data for key, v in idata.posterior.coords.items()}
    for group in ("observed_data", "constant_data"):
        if group in idata.children:
            idata_coords.update({key: v.data for key, v in idata[group].coords.items()})
    constant_data_ = _build_constant_data({}, idata_coords, new_model.model)
    mock_compile_forward_sampling_function.assert_called_once_with(
        outputs=outputs_,
        vars_in_trace=vars_in_trace_,
        basic_rvs=new_model.model.basic_RVs,
        constant_data=constant_data_,
        volatile_vars=set(outputs_),
        allow_input_downcast=True,
        accept_inplace=True,
    )

    assert isinstance(pp, xr.DataTree)
    assert "posterior_predictive" in pp

    samples = pp.posterior_predictive.test_rv
    assert isinstance(samples, xr.DataArray)
    assert isinstance(samples.data, dask.array.Array)
    assert samples.data.shape == (1, prior_draws, len(new_fake_dataset), new_n_observed_features)
    assert samples.data.chunksize == (1, batch_size, len(new_fake_dataset), new_n_observed_features)
    assert len(pp.posterior_predictive.observation) == len(new_fake_dataset)

    if var_names is None:
        return

    for var_name in var_names:
        if var_name == "test_rv":
            continue
        samples = pp.posterior_predictive[var_name]
        assert isinstance(samples, xr.DataArray)
        assert isinstance(samples.data, dask.array.Array)
        assert samples.data.shape == (1, prior_draws, *idata.posterior[var_name].shape[2:])
        assert samples.data.chunksize == (1, batch_size, *idata.posterior[var_name].shape[2:])


_expected_plot_groups = {
    0: 1,
    1: 1,
    2: 3,
    3: 11,
    4: 39,
}


@pytest.fixture(scope="module", params=range(5), ids=str)
def depth_parameters(request):
    return request.param, _expected_plot_groups[request.param]


@pytest.mark.parametrize("use_depth", (True, False))
def test_model_get_predictions_data(use_depth, prediction_model_ppsamples, depth_parameters):
    depth, expected_plot_groups = depth_parameters
    model, n_observed_features, pp, batched = prediction_model_ppsamples
    if batched and depth > 0:
        pytest.skip("Higher depths are only tested without the dask backend")

    if use_depth:
        level = None
    else:
        if depth < 2:
            pytest.skip("There is no level corresponding to depth of 0 or 1")
        level = ["group", "cage", "ids", "all"][depth - 2]
        depth = None

    expected, samples, reduced_observations = model.get_predictions_data(
        pp, var_name="test_rv", depth=depth, level=level, num_pp_samples=100
    )
    assert isinstance(expected.data, np.ndarray)
    assert isinstance(samples.data, np.ndarray)
    assert isinstance(reduced_observations.data, np.ndarray)
    assert set(expected.dims) == {"plot_group", "bins", "feature"}
    assert set(reduced_observations.dims) == {"plot_group", "bins", "feature"}
    assert set(samples.dims) == {"plot_group", "samples", "bins", "feature"}
    assert len(samples.coords["samples"]) == 100
    assert len(samples.coords["plot_group"]) == expected_plot_groups
    assert len(samples.coords["bins"]) == 10
    assert len(samples.coords["feature"]) == n_observed_features


@patch("homepy.models.base.NestedHierarchy", return_value=None)
@patch.object(Model, "get_nested_hierarchies", return_value=["level0", "level1"])
def test_model_get_predictions_data_error(get_nested_hierarchies, NestedHierarchy):
    config = {"a": 0, "b": 1}
    model = Model(
        blocks_config={"test": TestBlock},
        config=config,
    )
    with pytest.raises(ValueError, match="Can only specify one of depth and level"):
        model.get_predictions_data(None, depth=1, level="group")


def mock_prediction_data():
    def mock(self, idata, var_name, depth=None, level=None, num_pp_samples=100, selected=None):
        assert level is None  # Not doing anything with this in the mock
        if depth is None:
            depth = max(_expected_plot_groups)
        expected_plot_groups = _expected_plot_groups[depth]
        samples = xr.DataArray(
            np.zeros(
                (
                    expected_plot_groups,
                    num_pp_samples,
                    len(idata.posterior.time_bin),
                    len(idata.observed_data.feature),
                )
            ),
            dims=["plot_group", "samples", "bins", "feature"],
            coords={
                "plot_group": range(expected_plot_groups),
                "samples": range(num_pp_samples),
                "feature": idata.observed_data.feature,
                "bins": idata.posterior.time_bin.data,
            },
        )
        expected = samples.mean(["samples"])
        reduced_observations = samples.mean(["samples"])
        return expected, samples, reduced_observations

    return mock


@patch.object(plt.Axes, "set_ylabel", new_callable=MagicMock)
@patch.object(plt.Axes, "set_title", new_callable=MagicMock)
@patch.object(plt.Axes, "legend", new_callable=MagicMock)
@patch.object(plt.Axes, "plot", new_callable=MagicMock)
@patch.object(Model, "get_predictions_data", new_callable=mock_prediction_data)
def test_model_plot_predictions(
    mocked_get_predictions_data,
    mocked_plot,
    mocked_legend,
    mocked_title,
    mocked_ylabel,
    prediction_gp_model,
    depth_parameters,
):
    model, idata, prior_draws, n_observed_features = prediction_gp_model
    depth, expected_plot_groups = depth_parameters
    model.plot_predictions(idata, depth=depth, num_pp_samples=100)
    assert mocked_plot.call_count == 3 * n_observed_features * expected_plot_groups
    assert mocked_legend.call_count == 1
    assert mocked_title.call_count == n_observed_features
    assert mocked_ylabel.call_count == expected_plot_groups
    plt.close("all")


@pytest.fixture(scope="module", params=range(5), ids=str)
def depth_selected_parameters(request):
    return request.param, {"group": "A", "cage": 0, "ids": 0}


def test_model_get_predictions_data_with_selected(
    prediction_model_ppsamples, depth_selected_parameters
):
    depth, selected = depth_selected_parameters
    expected_plot_groups = 1
    model, n_observed_features, pp, batched = prediction_model_ppsamples
    if batched and depth > 0:
        pytest.skip("Higher depths are only tested without the dask backend")

    expected, samples, reduced_observations = model.get_predictions_data(
        pp, var_name="test_rv", depth=depth, selected=selected, num_pp_samples=100
    )
    assert len(expected.coords["plot_group"]) == expected_plot_groups
    assert len(samples.coords["plot_group"]) == expected_plot_groups
    assert len(reduced_observations.coords["plot_group"]) == expected_plot_groups


def _testing_model(dataset, nested_hierarchies=None):
    if nested_hierarchies is None:
        nested_hierarchies = ["group", "cage", "ids"]
    blocks_config = dict(
        hierarchies=SortNestedHierarchies,
        baseline_activity=BaselineActivity,
        linear_long_term_trend=LinearLongTermTrend,
        likelihood=NegBinLikelihood,
    )

    config = dict(
        hierarchies=dict(
            nested_hierarchies=nested_hierarchies,
            time_columns=["week"],
        ),
        baseline_activity=dict(
            nested_hierarchies=nested_hierarchies,
            coef_dims="feature",
        ),
        linear_long_term_trend=dict(
            nested_hierarchies=nested_hierarchies,
            coef_dims="feature",
            parametrization="centered",
        ),
        likelihood=dict(
            observed_features=["featureA"],
            observed_dims=["observation", "feature"],
            concentration_prior=[1],
        ),
    )

    coords = dict(
        observation=dataset.index,
        feature=["A"],
    )

    return Model(
        blocks_config,
        data=dataset,
        config=config,
        coords=coords,
    )


@pytest.mark.parametrize("repeated_cage_identifiers", (True, False))
def test_find_group_related_rvs(repeated_cage_identifiers):

    dataset = fake_dataset.copy()
    if repeated_cage_identifiers:
        # Make cages go from 0 to n in all groups
        dataset["cage"] = dataset.groupby("group")["cage"].transform(
            lambda x: pd.Categorical(x).rename_categories(range(np.unique(x).size))
        )

    model = _testing_model(dataset)

    resample_groups = [{"group": "A"}]
    expected_varnames = {
        v.name
        for v in model.model.value_vars
        if ("_A_" in v.name or "_group" in v.name) and "weight" not in v.name
    }
    assert set(model._find_group_related_rvs(resample_groups)) == expected_varnames

    resample_groups = [{"group": "A", "cage": 0}]
    expected_varnames = {
        v.name
        for v in model.model.value_vars
        if ("_A_0_" in v.name or "_A_cage" in v.name) and "weight" not in v.name
    }
    assert set(model._find_group_related_rvs(resample_groups)) == expected_varnames

    resample_groups = [{"cage": 0}]
    # Should be the same as before when there are no repeated cage identifiers
    if repeated_cage_identifiers:
        expected_varnames = {
            v.name
            for v in model.model.value_vars
            if ("_0_" in v.name or "_cage" in v.name) and "weight" not in v.name
        }
    assert set(model._find_group_related_rvs(resample_groups)) == expected_varnames

    resample_groups = [{"group": "A"}, {"group": "B"}]
    expected_varnames = {
        v.name
        for v in model.model.value_vars
        if ("_A_" in v.name or "_B_" in v.name or "_group" in v.name) and "weight" not in v.name
    }
    assert set(model._find_group_related_rvs(resample_groups)) == expected_varnames

    # "cage": "0" is a string on purpose, to test indifference to type!
    resample_groups = [{"group": "A", "cage": "0"}, {"group": "B"}]
    expected_varnames = {
        v.name
        for v in model.model.value_vars
        if ("_A_0_" in v.name or "A_cage" in v.name or "_B_" in v.name or "_group" in v.name)
        and "weight" not in v.name
    }
    assert set(model._find_group_related_rvs(resample_groups)) == expected_varnames

    # "cage": "1" is a string on purpose, to test indifference to type!
    resample_groups = [{"group": "A", "cage": 0}, {"group": "B", "cage": "1"}]
    expected_varnames = {
        v.name
        for v in model.model.value_vars
        if ("_A_0_" in v.name or "A_cage" in v.name or "_B_1_" in v.name or "B_cage" in v.name)
        and "weight" not in v.name
    }
    assert set(model._find_group_related_rvs(resample_groups)) == expected_varnames

    resample_groups = [{"cage": 0}, {"cage": 1}]
    # Should be the same as before when there are no repeated cage identifiers
    if repeated_cage_identifiers:
        expected_varnames = {
            v.name
            for v in model.model.value_vars
            if ("_0_" in v.name or "_1_" in v.name or "_cage" in v.name) and "weight" not in v.name
        }
    assert set(model._find_group_related_rvs(resample_groups)) == expected_varnames


def test_resample_groups(batched_prediction, prediction_baseline_model, caplog):
    caplog.clear()
    caplog.set_level(logging.INFO)

    model, idata, _, _ = prediction_baseline_model
    # DataTree.copy is shallow by default, so we need a deep copy to avoid
    # leaking the in-place disturbances below into the module-scoped fixture
    idata = idata.copy(deep=True)

    if batched_prediction:
        batch_size = 50
        sample_postpred_method = partial(
            model.batched_sample_posterior_predictive,
            batch_size=batch_size,
        )
        logger_name = "homepy"
    else:
        sample_postpred_method = partial(
            model.sample_posterior_predictive,
            progressbar=False,
        )
        logger_name = "pymc.sampling.forward"

    pp = sample_postpred_method(idata)
    pp = model.get_predictions_data(pp, depth=3)[1]
    assert pp.sel({"plot_group": "A_0"}).mean() < 50
    assert pp.sel({"plot_group": "B_1"}).mean() < 50

    # Disturb idata to generate higher values
    idata.posterior["intercept_coefs_A_0_ids"] += 100
    idata.posterior["intercept_coefs_B_1_ids"] += 100

    pp = sample_postpred_method(idata)
    pp = model.get_predictions_data(pp, depth=3)[1]
    assert pp.sel({"plot_group": "A_0"}).mean() > 50
    assert pp.sel({"plot_group": "B_1"}).mean() > 50

    assert caplog.record_tuples[0] == (logger_name, logging.INFO, "Sampling: [y]")
    caplog.clear()

    pp = sample_postpred_method(idata, resample_groups={"group": "A", "cage": 0})
    pp = model.get_predictions_data(pp, depth=3)[1]
    assert pp.sel({"plot_group": "A_0"}).mean() < 50
    assert pp.sel({"plot_group": "B_1"}).mean() > 50

    assert caplog.record_tuples[0] == (
        logger_name,
        logging.INFO,
        "Sampling: [intercept_coefs_A_0_ids_raw, intercept_coefs_A_cage_raw, y]",
    )
    caplog.clear()

    pp = sample_postpred_method(
        idata, resample_groups=[{"group": "A", "cage": 0}, {"group": "B", "cage": 1}]
    )
    pp = model.get_predictions_data(pp, depth=3)[1]
    assert pp.sel({"plot_group": "A_0"}).mean() < 50
    assert pp.sel({"plot_group": "B_1"}).mean() < 50

    assert caplog.record_tuples[0] == (
        logger_name,
        logging.INFO,
        "Sampling: [intercept_coefs_A_0_ids_raw, intercept_coefs_A_cage_raw, intercept_coefs_B_1_ids_raw, intercept_coefs_B_cage_raw, y]",
    )
    caplog.clear()
    caplog.set_level(logging.WARNING)


def test_try_json_dumps():
    good = {"a": 0, "1": "Exp", "other": None}
    res = _try_json_dumps(good)
    assert json.loads(res) == good

    bad = {"a": np.array(0)}
    msg = re.escape(
        "Could not convert config dict to json format. It will not be stored as an "
        "attribute of the inference data.\n Error: Object of type ndarray is not JSON "
        "serializable"
    )
    with pytest.warns(UserWarning, match=msg):
        res = _try_json_dumps(bad)
        assert res == "{}"


@pytest.fixture(scope="module")
def simple_fake_model():
    return _testing_model(fake_dataset)


@pytest.fixture(scope="module", params=[[], ["group"], ["group", "cage"], ["group", "cage", "ids"]])
def fake_model(request):
    return _testing_model(fake_dataset, request.param)


@pytest.mark.parametrize("random_effects", [[], ["ids"], ["cage", "ids"]])
def test_get_random_effects_rvs(simple_fake_model, random_effects):
    model = simple_fake_model
    level_random_effect_rvs = model.get_random_effects_rvs(random_effects)
    if len(random_effects) == 0:
        assert level_random_effect_rvs == {}
        return
    for k in level_random_effect_rvs:
        assert k.level in random_effects


@pytest.mark.parametrize("random_effects", [[], ["cage"], ["group", "ids"]])
def test_implied_fixed_effects(fake_model, random_effects):
    model = fake_model
    nested_hierarchies = model.hierarchy.nested_hierarchies
    if any(random_effect not in nested_hierarchies for random_effect in random_effects):
        with pytest.raises(ValueError, match="Unknown random effect"):
            model.implied_fixed_effects(random_effects)
        return
    expected_fixed_effects = (
        nested_hierarchies
        if len(random_effects) == 0
        else nested_hierarchies[: min(nested_hierarchies.index(r) for r in random_effects)]
    )
    expected_random_effects = (
        []
        if len(random_effects) == 0
        else nested_hierarchies[min(nested_hierarchies.index(r) for r in random_effects) :]
    )
    if len(random_effects) == 0:
        assert model.implied_fixed_effects(random_effects) == expected_fixed_effects
        return
    if expected_random_effects != random_effects:
        expected_warning_message = (
            "The random effects for the expected observations method operate like a cutoff. "
            "All levels of the hierarchy tree that are at a greater depth than the shallowest "
            "random_effect entry supplied are considered to be random.\n"
            f"As a consequence, the random effect levels will be taken as {expected_random_effects} "
            f"instead of the supplied {random_effects}."
        )
        with pytest.warns(UserWarning) as record:
            assert model.implied_fixed_effects(random_effects) == expected_fixed_effects
            assert record[0].message.args[0] == expected_warning_message


@pytest.mark.parametrize(
    ["long_term_column", "fixed_effects", "drop_bins"],
    [
        (None, [], False),
        (None, ["group"], False),
        ("cage", ["group"], False),
        ("cage", ["group"], True),
        ("cage", ["group", "cage"], True),
    ],
)
def test_get_fixed_effect_observations(
    simple_fake_model, long_term_column, fixed_effects, drop_bins
):
    model = simple_fake_model
    if drop_bins:
        data = fake_dataset.query("bins != 0 and group != 'A'").reset_index(drop=True)
    else:
        data = fake_dataset
    fixed_effect_observations, consistent_time_bins = model.get_fixed_effect_observations(
        data,
        fixed_effects=fixed_effects,
        long_term_column=long_term_column,
        time_bins_column="bins",
    )
    if drop_bins:
        assert np.array_equal(consistent_time_bins, np.arange(1, 10))
    else:
        assert np.array_equal(consistent_time_bins, np.arange(10))
    columns = (
        fixed_effects
        if (long_term_column is None or long_term_column in fixed_effects)
        else [long_term_column] + fixed_effects
    )
    if len(columns) == 0:
        assert len(fixed_effect_observations) == 1
        assert fixed_effect_observations.index.name is None
        assert fixed_effect_observations.index.values[0] == "all_data"
        assert np.array_equal(fixed_effect_observations.iloc[0], consistent_time_bins)
    else:
        gdf = data.groupby(columns)
        assert len(gdf.groups) == len(fixed_effect_observations)
        for group, subdf in gdf:
            if len(group) == 1:
                group = group[0]
            assert np.array_equal(
                subdf.loc[fixed_effect_observations[group], "bins"], consistent_time_bins
            )


def get_parent_random_variable_apply(graph):
    found_rvs = []

    def expand(node):
        if node.owner:
            if isinstance(node.owner.op, pytensor.tensor.random.basic.RandomVariable):
                found_rvs.append(node.owner)
            else:
                return node.owner.inputs

    list(pytensor.graph.basic.walk(graph, expand=expand))
    return found_rvs


def test_compile_between_and_within_subjects(simple_fake_model):
    model = simple_fake_model
    idata = model.sample_prior_predictive(1)
    idata["posterior"] = idata.prior.dataset
    random_rvs = model.get_random_effects_rvs(["cage", "ids"])
    func = model.compile_between_and_within_subjects(
        means=list(model.get_observed_means().values()),
        grouped_random_effects_rvs=random_rvs,
        observation_indexes=model.get_fixed_effect_observations(
            data=model.preprocessed_data,
            fixed_effects=["group"],
            long_term_column=None,
            time_bins_column="bins",
        )[0],
        idata=idata,
        # Keep the graph unoptimized so that the structural assertions below
        # can still find the named variables
        mode="FAST_COMPILE",
    )
    # Assert that the random effect RVs are not inputs to the function
    assert (
        len(
            set(func.maker.fgraph.inputs)
            & {rv.name for level in random_rvs.values() for _, rv in level}
        )
        == 0
    )

    # Separate the within and between random effect branches
    def name_trimmer(name):
        if name.endswith("_raw"):
            return name[:-4]
        else:
            return name

    # PyTensor >= 3 stores the Join axis as an op parameter instead of the
    # first input, so the stacked branches are inputs 0 and 1
    within = func.maker.fgraph.outputs[0].owner.inputs[0]
    between = func.maker.fgraph.outputs[0].owner.inputs[1]
    for level in random_rvs.values():
        orig_rv0 = level[0][1]
        within_rv = get_parent_random_variable_apply(
            list(pytensor.graph.basic.get_var_by_name([within], name_trimmer(orig_rv0.name)))
        )[0]
        for _, level_rv in level:
            assert (
                within_rv
                is get_parent_random_variable_apply(
                    pytensor.graph.basic.get_var_by_name([within], name_trimmer(level_rv.name))
                )[0]
            )
        between_rv = get_parent_random_variable_apply(
            list(pytensor.graph.basic.get_var_by_name([between], name_trimmer(orig_rv0.name)))
        )[0]
        for _, level_rv in level[1:]:
            assert (
                between_rv
                is not get_parent_random_variable_apply(
                    pytensor.graph.basic.get_var_by_name([between], name_trimmer(level_rv.name))
                )[0]
            )


def test_expected_observations_numerics():
    rng = np.random.default_rng(42)
    ngroups = 2
    ninds = 5
    nobs = 1000
    mu_groups = np.array([0, 1.0])
    mu_inds = rng.normal(mu_groups[:, None], 0.1, size=(ngroups, ninds))
    groups, individuals, bins = np.meshgrid(
        np.arange(ngroups, dtype="int"),
        np.arange(ninds, dtype="int"),
        np.arange(nobs, dtype="int"),
        indexing="ij",
    )
    data = pd.concat(
        [
            pd.Series(groups.flatten(), name="group").to_frame(),
            pd.Series(individuals.flatten(), name="individual").to_frame(),
            pd.Series(bins.flatten(), name="bins").to_frame(),
            pd.Series(
                rng.normal(mu_inds[..., None], 0.2, size=(ngroups, ninds, nobs)).flatten(),
                name="observation",
            ).to_frame(),
        ],
        axis=1,
    )

    blocks_config = {
        "h": SortNestedHierarchies,
        "i": BaselineActivity,
        "l": NormalLikelihood,
    }
    config = {
        "h": {
            "nested_hierarchies": ["group", "individual"],
            "time_columns": ["bins"],
        },
        "i": {
            "name_prefix": "intercept",
            "nested_hierarchies": ["group", "individual"],
            "parametrization": "non-centered",
            "coef_dims": ["feature"],
        },
        "l": {
            "rv_name": "y",
            "observed_features": ["observation"],
            "observed_dims": ["observation", "feature"],
            "sigma_prior": [1],
        },
    }
    model = Model(
        blocks_config=blocks_config,
        data=data,
        config=config,
        coords={"observation": data.index, "feature": ["obs"]},
    )

    idata = xr.DataTree.from_dict(
        {
            "posterior": xr.Dataset(
                dict(
                intercept_prior_mu=xr.DataArray(
                    np.zeros((4, 1000, 1)),
                    dims=["chain", "draw", "feature"],
                    coords={"chain": range(4), "draw": range(1000), "feature": ["obs"]},
                ),
                intercept_coefs_group_raw=xr.DataArray(
                    np.broadcast_to(np.array([[0.0], [1.0]]), (4, 1000, 2, 1)),
                    dims=["chain", "draw", "group", "feature"],
                    coords={
                        "chain": range(4),
                        "draw": range(1000),
                        "group": ["0", "1"],
                        "feature": ["obs"],
                    },
                ),
                intercept_coefs_group=xr.DataArray(
                    np.broadcast_to(np.array([[0.0], [1.0]]), (4, 1000, 2, 1)),
                    dims=["chain", "draw", "group", "feature"],
                    coords={
                        "chain": range(4),
                        "draw": range(1000),
                        "group": ["0", "1"],
                        "feature": ["obs"],
                    },
                ),
                intercept_weight_individual=xr.DataArray(
                    0.1 * np.ones((4, 1000, 1)),
                    dims=["chain", "draw", "feature"],
                    coords={"chain": range(4), "draw": range(1000), "feature": ["obs"]},
                ),
                obs_noise=xr.DataArray(
                    0.2 * np.ones((4, 1000, 1)),
                    dims=["chain", "draw", "feature"],
                    coords={"chain": range(4), "draw": range(1000), "feature": ["obs"]},
                ),
                )
            )
        }
    )
    expected_observations = model.expected_observations(
        idata,
        random_effects=["individual"],
        long_term_column=None,
        time_bins_column="bins",
        progress_bar=False,
    )
    y = expected_observations.y.sel(feature="obs").transpose(
        "sample", "fixed_effect", "random_effect", "bins"
    )
    # Assert that the expected observations don't depend on the time bins dimension
    assert np.all(y.data[..., 0][..., None] == y.data)

    # Assert that the expected difference between the fixed effects is:
    # 1) All close to 1 for the within random effects condition
    # 2) Normally distributed around 1 with 0.1 standard deviation for the between random effects
    #    condition
    ED = y.sel(bins=0, fixed_effect=1) - y.sel(bins=0, fixed_effect=0)
    np.testing.assert_allclose(ED.sel(random_effect="within").data, 1)
    btwn = ED.sel(random_effect="between")
    np.testing.assert_allclose(btwn.mean("sample").data, 1, rtol=2e-1)
    np.testing.assert_allclose(btwn.std("sample").data, 0.2, atol=1e-1)


@pytest.fixture(scope="module")
def fake_idata(fake_model):
    model = fake_model.model
    ip = pm.initial_point.make_initial_point_fn(model=model, return_transformed=False)(42)
    data_vars = {}
    for name, vals in ip.items():
        try:
            dims = model.named_vars_to_dims[name]
        except KeyError:
            dims = ()
        dims = ["chain", "draw", *dims]
        coords = model.coords
        coords["chain"] = [0]
        coords["draw"] = [0]
        data_vars[name] = xr.DataArray(
            np.asarray(vals)[None, None, :],
            dims=dims,
            coords={dim: list(coords[dim]) for dim in dims},
        )
    return xr.DataTree.from_dict({"posterior": xr.Dataset(data_vars)})


def test_expected_observations(fake_model, fake_idata):
    model = fake_model
    idata = fake_idata
    if "cage" not in model.hierarchy.nested_hierarchies:
        random_effects = []
        implied_fixed_effects = model.hierarchy.nested_hierarchies
    else:
        random_effects = ["cage"]
        implied_fixed_effects = model.hierarchy.nested_hierarchies[
            : model.hierarchy.nested_hierarchies.index("cage")
        ]
    if implied_fixed_effects == []:
        fixed_effects_coords = pd.Index(["all_data"], name=None)
    else:
        fixed_effects_coords = (
            model.preprocessed_data.groupby(implied_fixed_effects).apply(len).index
        )
    expected_observations = model.expected_observations(
        idata=idata,
        random_effects=random_effects,
    )
    assert set(expected_observations.data_vars) == {rv.name for rv in model.model.observed_RVs}
    assert (expected_observations.coords["fixed_effect"] == fixed_effects_coords).all()
    if (
        not isinstance(fixed_effects_coords, pd.MultiIndex)
        and fixed_effects_coords.name is not None
    ):
        assert (
            expected_observations.coords[fixed_effects_coords.name] == fixed_effects_coords
        ).all()
    assert np.array_equal(expected_observations.coords["random_effect"], ["within", "between"])
    assert np.array_equal(np.sort(expected_observations.coords["bins"]), np.arange(10))
    assert (
        expected_observations.coords["sample"]
        == idata.posterior.dataset.stack(sample=["chain", "draw"]).sample
    ).all()
    for rv_name, eobs in expected_observations.data_vars.items():
        assert set(eobs.dims) == set(
            ["sample", "fixed_effect", "random_effect", "bins"]
            + list(model.model.named_vars_to_dims[rv_name][1:])
        )

    try:
        with open("temp_file.nc", "wb") as fp:
            # We need to set the engine because we are writing to a file object
            model.save_expected_observations(expected_observations, fp, engine="scipy")
        with open("temp_file.nc", "rb") as fp:
            xr.testing.assert_identical(
                model.load_expected_observations(fp, engine="scipy"),
                expected_observations,
            )
    finally:
        import os

        if os.path.exists("temp_file.nc"):
            os.remove("temp_file.nc")


def test_get_var_names_to_resample():

    dataset = fake_dataset.copy()
    # The training data will miss whole cage under group A and the individual 37 which belongs to
    # groups C - cage 10
    train_dataset = dataset.query("cage != 3 and ids != 37")
    test_dataset = dataset

    train_model = _testing_model(train_dataset)
    idata = train_model.sample_prior_predictive(draws=10)
    idata.posterior = idata.prior

    model = _testing_model(test_dataset)

    observed_varnames = {"y"}
    changed_size_varnames = {
        rv.name
        for rv in model.model.basic_RVs + model.model.deterministics
        if "_A_cage" in rv.name or "_C_10_ids" in rv.name
    }
    expected_varnames = observed_varnames | changed_size_varnames
    assert set(model.get_var_names_to_resample(idata)) == expected_varnames

    resample_groups = [{"group": "A"}]
    resampled_varnames = {
        v.name
        for v in model.model.value_vars
        if "_A_" in v.name or ("_group" in v.name and "weight" not in v.name)
    }
    expected_varnames = observed_varnames | changed_size_varnames | resampled_varnames
    assert (
        set(model.get_var_names_to_resample(idata, resample_groups=resample_groups))
        == expected_varnames
    )

    resample_groups = [{"group": "A", "cage": 0}]
    resampled_varnames = {
        v.name
        for v in model.model.value_vars
        if "_A_0_" in v.name or ("_A_cage" in v.name and "weight" not in v.name)
    }
    expected_varnames = observed_varnames | changed_size_varnames | resampled_varnames
    assert (
        set(model.get_var_names_to_resample(idata, resample_groups=resample_groups))
        == expected_varnames
    )
