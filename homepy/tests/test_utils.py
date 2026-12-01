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


import arviz as az
import numpy as np
import pymc as pm
import pytest
import scipy.stats as st

from homepy.tests.utils import get_keys_nested_dict
from homepy.utils import (
    CenteredNormal,
    compute_scalar_log_likelihood,
    dims_to_tuple,
    find_changed_free_rv_names,
    get_model_logp_function,
    make_sum_zero_hh,
    number_free_parameters,
    number_observed_datapoints,
)


def test_get_keys_nested_dict():
    d = {
        "a": {
            "b": {0, 1},
            "c": {
                "d": {2, 3},
                "e": {4},
            },
        },
        "f": {5, 6},
    }

    assert set(get_keys_nested_dict(d)) == {"a", "b", "c", "d", "e", "f"}
    assert set(get_keys_nested_dict(d, leaf_keys=False)) == {"a", "c"}


@pytest.mark.parametrize(
    "dims, expected_output",
    [
        (None, ()),
        ("dim", ("dim",)),
        (("dim",), ("dim",)),
        (["dim"], ("dim",)),
        (("dim1", "dim2"), ("dim1", "dim2")),
        (["dim1", "dim2"], ("dim1", "dim2")),
    ],
)
def test_dims_to_tuple(dims, expected_output):
    assert dims_to_tuple(dims) == expected_output


@pytest.mark.parametrize("n", (2, 5, 9))
def test_make_sum_zero_hh(n):
    # Column vector with 1 in the first entry and zeros elsewhere
    e_1 = np.eye(n, 1)
    Q = make_sum_zero_hh(n)
    np.testing.assert_allclose(Q @ e_1, np.full((n, 1), 1 / np.sqrt(n)))
    np.testing.assert_allclose(Q @ Q @ e_1, e_1, atol=1e-15)


class TestCenteredNormal:
    @pytest.mark.parametrize("axis", (-1, 0, 1))
    @pytest.mark.parametrize("size", (2, 5, 10))
    def test_basic(self, size, axis):
        with pm.Model(coords={"a": range(size), "b": range(size)}) as m:
            x1 = CenteredNormal("x1", sigma=1, dims=("a", "b"), axis=axis)
            x2 = CenteredNormal("x2", sigma=2, dims=("a", "b"), axis=axis)

        raw1, raw2 = m["x1_truncated_"], m["x2_truncated_"]
        assert raw1 in m.free_RVs
        assert isinstance(raw1.owner.op, pm.Normal)
        assert x1 in m.deterministics
        assert x1.name == "x1"

        raw_test = raw1.eval()
        x_eval = x1.eval({raw1: raw_test})
        np.testing.assert_allclose(x2.eval({raw2: raw_test}), 2 * x_eval)
        assert np.allclose(x_eval.sum(axis=axis), 0, atol=1e-6)
        assert not np.allclose(x_eval.sum(axis=1 - abs(axis)), 0, atol=1e-3)

    def test_errors(self):
        dims = ("a", "b")
        coords = {"a": range(5), "b": range(1)}
        with pm.Model(coords=coords) as m:
            with pytest.raises(np.exceptions.AxisError):
                CenteredNormal("x", 1.0, dims=dims, axis=2)

            with pytest.raises(np.exceptions.AxisError):
                CenteredNormal("x", 1.0, dims=dims, axis=-3)

            with pytest.raises(ValueError, match="Axis size must be larger than 1"):
                CenteredNormal("x", 1.0, dims=dims, axis=1)


def test_number_free_parameters():
    with pm.Model() as model:
        pm.Normal("x", shape=3)

    assert number_free_parameters(model) == 3

    with model:
        pm.Dirichlet("y", [1, 1, 1], shape=(4, 3))

    assert number_free_parameters(model) == 3 + 8

    with model:
        pm.Dirichlet("z", [1, 1, 1], shape=(4, 3), transform=None)

    assert number_free_parameters(model) == 3 + 8 + 12

    with model:
        obs = pm.Normal("obs", 0, 1, observed=np.zeros((3, 3)))

    assert number_free_parameters(model) == 3 + 8 + 12

    with model:
        pm.Normal("w", obs, shape=(3, 3))

    assert number_free_parameters(model) == 3 + 8 + 12 + 9


def test_number_observed_datapoints():
    with pm.Model() as model:
        x = pm.Normal("x")
        y = pm.Normal("y", x, observed=np.zeros((5, 4)))
        z = pm.Normal("z", x, observed=np.zeros((3,)))

    assert number_observed_datapoints(model) == 23


class TestComputeScalarLogLikelihood:
    @pytest.mark.parametrize("single_chain", (True, False))
    def test_univariate(self, single_chain):
        with pm.Model() as model:
            x = pm.Normal("x")
            y = pm.HalfNormal("y")
            z = pm.Normal("z", x, y, observed=[0, 1])

        x_values = np.arange(10)
        y_values = np.linspace(1, 2, 10)

        idata = az.from_dict(
            dict(
                posterior=dict(
                    x=x_values.reshape(1, 10) if single_chain else x_values.reshape(2, 5),
                    y=y_values.reshape(1, 10) if single_chain else y_values.reshape(2, 5),
                )
            )
        )
        assert np.all(
            np.isclose(
                compute_scalar_log_likelihood(model, idata),
                st.norm(x_values, y_values).logpdf(0) + st.norm(x_values, y_values).logpdf(1),
            )
        )

    @pytest.mark.parametrize("single_chain", (True, False))
    def test_multivariate(self, single_chain):
        with pm.Model() as model:
            x = pm.Dirichlet("x", [1, 1, 1])
            z = pm.Normal("z", x, observed=[0.1, 0.2, 0.7])

        x_values = st.dirichlet([1, 1, 1]).rvs(10)
        idata = az.from_dict(
            dict(
                posterior=dict(
                    x=x_values.reshape(1, 10, 3) if single_chain else x_values.reshape(2, 5, 3)
                )
            )
        )
        assert np.all(
            np.isclose(
                compute_scalar_log_likelihood(model, idata),
                st.norm(x_values, 1).logpdf([0.1, 0.2, 0.7]).sum(-1),
            )
        )

    def test_multiple_likelihoods(self):
        with pm.Model() as model:
            x = pm.Normal("x")
            y = pm.HalfNormal("y")
            z1 = pm.Normal("z1", x, y, observed=0)
            z2 = pm.Normal("z2", x, y, observed=1)

        x_values = np.arange(10)
        y_values = np.linspace(1, 2, 10)

        idata = az.from_dict(
            dict(
                posterior=dict(
                    x=x_values.reshape(1, 10),
                    y=y_values.reshape(1, 10),
                )
            )
        )
        assert np.all(
            np.isclose(
                compute_scalar_log_likelihood(model, idata),
                st.norm(x_values, y_values).logpdf(0) + st.norm(x_values, y_values).logpdf(1),
            )
        )

    def test_unused_var(self):
        with pm.Model() as model:
            x = pm.Normal("x")
            y = pm.HalfNormal("y")  # not used in the likelihood on purpose
            z = pm.Normal("z", x, observed=0)

        x_values = np.arange(10)
        y_values = np.linspace(1, 2, 10)

        idata = az.from_dict(
            dict(
                posterior=dict(
                    x=x_values.reshape(1, 10),
                    y=y_values.reshape(1, 10),
                )
            )
        )
        assert np.all(
            np.isclose(compute_scalar_log_likelihood(model, idata), st.norm(x_values, 1).logpdf(0))
        )

    def test_no_likelihood(self):
        with pm.Model() as model:
            x = pm.Normal("x")

        x_values = np.arange(10)

        idata = az.from_dict(dict(posterior=dict(x=x_values.reshape(1, 10))))
        assert np.all(compute_scalar_log_likelihood(model, idata) == 0)

    def test_potential_warning(self):
        with pm.Model() as model:
            x = pm.Normal("x")
            y = pm.Potential("y", x + 1)
            z = pm.Normal("z", x, observed=0)

        x_values = np.arange(10)
        idata = az.from_dict(dict(posterior=dict(x=x_values.reshape(1, 10))))

        with pytest.warns(UserWarning, match="Model contains Potentials"):
            log_like = compute_scalar_log_likelihood(model, idata)

        assert np.all(np.isclose(log_like, st.norm(x_values, 1).logpdf(0)))


def test_get_model_logp_function():
    with pm.Model() as model:
        mu = pm.Normal("mu", shape=10)
        sigma = pm.HalfNormal("sigma")
        llike = pm.StudentT("llike", nu=4, mu=mu, sigma=sigma, observed=np.arange(10))

    mu_test_val = np.arange(10)[::-1]
    sigma_test_val = 1
    assert np.isclose(
        get_model_logp_function(model)(mu_test_val, sigma_test_val),
        model.compile_logp(jacobian=False)(
            {"mu": mu_test_val, "sigma_log__": np.log(sigma_test_val)}
        ),
    )


def test_find_names_changed_free_rvs():

    with pm.Model() as m1:
        pm.HalfNormal("only_m1")
        pm.HalfNormal("both_unchanged", shape=(100,))
        pm.MvNormal("both_changed", np.ones(3), np.eye(3), size=(2,))
        pm.Normal("observed", observed=[1, 2, 3])

    with pm.Model() as m2:
        pm.HalfNormal("only_m2")
        pm.HalfNormal("both_unchanged", shape=(100,))
        pm.MvNormal("both_changed", np.ones(3), np.eye(3), size=(3,))
        pm.Normal("observed", observed=[1, 2, 3, 4])

    assert set(find_changed_free_rv_names(m1, m2)) == {"only_m2", "both_changed"}
    assert set(find_changed_free_rv_names(m2, m1)) == {"only_m1", "both_changed"}
