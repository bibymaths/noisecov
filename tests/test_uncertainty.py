"""Uncertainty estimates for the latent covariance."""

from __future__ import annotations

import numpy as np
import pytest

import noisecov as nc


def data(n_cells=150, n_features=3, seed=3):
    sim = nc.simulate_measurement_error(n_cells, n_features, noise_scale=0.5, random_state=seed)
    covariate = np.random.default_rng(seed).normal(size=(n_cells, 1))
    return sim.X + covariate, sim.sd, covariate


def profiled_nll(vech, X, sd, design):
    """Negative log likelihood as a function of vech(Sigma), mean profiled by GLS."""
    G = X.shape[1]
    Sigma = np.zeros((G, G))
    Sigma[np.tril_indices(G)] = vech
    Sigma = Sigma + np.tril(Sigma, -1).T
    precisions = [np.linalg.inv(Sigma + np.diag(s**2)) for s in sd]
    normal = sum(np.kron(P, np.outer(q, q)) for P, q in zip(precisions, design, strict=True))
    right = sum(np.outer(q, P @ x) for P, q, x in zip(precisions, design, X, strict=True))
    B = np.linalg.solve(normal, right.reshape(-1, order="F")).reshape(design.shape[1], G, order="F")
    total = 0.0
    for x, q, s, P in zip(X, design, sd, precisions, strict=True):
        r = x - q @ B
        total += 0.5 * (np.linalg.slogdet(Sigma + np.diag(s**2))[1] + r @ P @ r)
    return total


@pytest.mark.parametrize("with_covariate", [False, True])
def test_standard_errors_match_the_numerical_hessian(with_covariate):
    X, sd, covariate = data()
    covariates = covariate if with_covariate else None
    model = nc.HeteroscedasticGaussianCovariance(tolerance=1e-12).fit(X, sd, covariates=covariates)
    design = np.column_stack([np.ones(len(X)), *([covariate] if with_covariate else [])])
    rows, cols = np.tril_indices(3)
    point = model.covariance_[rows, cols]
    step = 1e-4
    basis = np.eye(point.size) * step
    hessian = np.array(
        [
            [
                (
                    profiled_nll(point + a + b, X, sd, design)
                    - profiled_nll(point + a - b, X, sd, design)
                    - profiled_nll(point - a + b, X, sd, design)
                    + profiled_nll(point - a - b, X, sd, design)
                )
                / (4 * step**2)
                for b in basis
            ]
            for a in basis
        ]
    )
    expected = np.sqrt(np.diag(np.linalg.inv(hessian)))
    standard_errors = model.covariance_standard_errors(X, sd, covariates=covariates)
    np.testing.assert_allclose(standard_errors[rows, cols], expected, rtol=1e-4)
    np.testing.assert_allclose(standard_errors, standard_errors.T)


def test_standard_errors_are_nan_with_a_warning_at_the_boundary():
    X, sd, _ = data()
    huge = np.full_like(sd, 50.0)
    model = nc.HeteroscedasticGaussianCovariance().fit(X, huge)
    with pytest.warns(RuntimeWarning, match="boundary"):
        standard_errors = model.covariance_standard_errors(X, huge)
    assert np.isnan(standard_errors).all()


@pytest.mark.parametrize("method", ["nonparametric", "parametric"])
def test_bootstrap_standard_error_matches_theory_without_measurement_error(method):
    X = np.random.default_rng(0).multivariate_normal(
        np.zeros(2), [[1.0, 0.5], [0.5, 2.0]], size=2_000
    )
    result = nc.bootstrap_covariance(
        X,
        np.zeros_like(X),
        estimator=nc.corrected_covariance,
        method=method,
        n_resamples=600,
        random_state=1,
    )
    S = nc.naive_covariance(X)
    theory = np.sqrt((S**2 + np.outer(np.diag(S), np.diag(S))) / len(X))
    np.testing.assert_allclose(result.standard_error, theory, rtol=0.15)
    np.testing.assert_array_equal(result.estimate, S)
    assert np.all(result.lower < result.estimate) and np.all(result.estimate < result.upper)
    assert result.resamples.shape == (600, 2, 2)


def test_bootstrap_is_reproducible_and_validates_arguments():
    X, sd, _ = data()
    kwargs = {"estimator": nc.corrected_covariance, "n_resamples": 20, "random_state": 5}
    first = nc.bootstrap_covariance(X, sd, **kwargs)
    second = nc.bootstrap_covariance(X, sd, **kwargs)
    np.testing.assert_array_equal(first.resamples, second.resamples)
    with pytest.raises(ValueError, match="method"):
        nc.bootstrap_covariance(X, sd, method="other", **kwargs)
    with pytest.raises(ValueError, match="n_resamples"):
        nc.bootstrap_covariance(X, sd, estimator=nc.corrected_covariance, n_resamples=1)
    with pytest.raises(ValueError, match="level"):
        nc.bootstrap_covariance(X, sd, level=1.5, **kwargs)


@pytest.mark.parametrize("method", ["nonparametric", "parametric"])
def test_bootstrap_accepts_full_error_covariance(method):
    X, sd, _ = data()
    error_cov = np.stack([np.diag(row**2) for row in sd])
    result = nc.bootstrap_covariance(
        X, error_cov=error_cov, method=method, n_resamples=50, random_state=2
    )
    np.testing.assert_allclose(result.estimate, nc.corrected_covariance(X, sd))
    assert np.all(result.standard_error > 0)


def test_standard_errors_do_not_depend_on_feature_units():
    sim = nc.simulate_measurement_error(2000, 3, random_state=2)
    scale = np.array([1000.0, 1.0, 1.0])
    base = nc.HeteroscedasticGaussianCovariance().fit(sim.X, sim.sd)
    scaled = nc.HeteroscedasticGaussianCovariance(tolerance=1e-12).fit(
        sim.X * scale, sim.sd * scale
    )
    np.testing.assert_allclose(
        scaled.covariance_standard_errors(sim.X * scale, sim.sd * scale),
        base.covariance_standard_errors(sim.X, sim.sd) * np.outer(scale, scale),
        rtol=0.05,
    )
