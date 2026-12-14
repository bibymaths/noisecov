"""The analytic ML gradient agrees with central finite differences."""

import sys
from pathlib import Path

import numpy as np
import pytest

import noisecov as nc

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from cases import inputs, parameters


@pytest.mark.parametrize("errors", ["sd", "error_cov"])
@pytest.mark.parametrize("with_covariates", [False, True])
def test_gradient_matches_finite_differences(errors, with_covariates):
    data = inputs()
    X = data["X"]
    columns = [np.ones(len(X))] + ([data["covariates"]] if with_covariates else [])
    arguments = (
        X,
        np.column_stack(columns),
        data["sd"] ** 2 if errors == "sd" else None,
        data["error_cov"] if errors == "error_cov" else None,
    )
    model = nc.HeteroscedasticGaussianCovariance()
    point = parameters()
    _, gradient = model._objective(point, *arguments)
    step = 1e-6
    numeric = np.array(
        [
            (
                model._objective(point + step * direction, *arguments)[0]
                - model._objective(point - step * direction, *arguments)[0]
            )
            / (2 * step)
            for direction in np.eye(point.size)
        ]
    )
    np.testing.assert_allclose(gradient, numeric, rtol=0, atol=1e-6)


def test_objective_does_not_depend_on_the_factorisation_block_size(monkeypatch):
    data = inputs()
    X = data["X"]
    arguments = (X, np.column_stack([np.ones(len(X)), data["covariates"]]), data["sd"] ** 2, None)
    model = nc.HeteroscedasticGaussianCovariance()
    value, gradient = model._objective(parameters(), *arguments)
    monkeypatch.setattr("noisecov.likelihood._BLOCK_BYTES", 1)  # one observation per block
    blocked_value, blocked_gradient = model._objective(parameters(), *arguments)
    np.testing.assert_allclose(blocked_value, value, rtol=1e-12)
    np.testing.assert_allclose(blocked_gradient, gradient, rtol=1e-10, atol=1e-14)
