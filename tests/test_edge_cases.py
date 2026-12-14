"""Behaviour at the edges of the model: extreme error bars, degenerate data, bad input."""

from __future__ import annotations

import numpy as np
import pytest

import noisecov as nc


@pytest.fixture(scope="module")
def sim():
    return nc.simulate_measurement_error(200, 6, random_state=1)


def ml(X, sd=None, **kwargs):
    return nc.HeteroscedasticGaussianCovariance().fit(X, sd, **kwargs).covariance_


def factor(X, sd, rank=2):
    return nc.HeteroscedasticFactorAnalysis(rank).fit(X, sd).covariance_


def test_zero_sd_reduces_to_ordinary_covariance(sim):
    zero = np.zeros_like(sim.X)
    np.testing.assert_array_equal(nc.corrected_covariance(sim.X, zero), nc.naive_covariance(sim.X))
    # Without measurement error the Gaussian MLE uses divisor C.
    np.testing.assert_allclose(ml(sim.X, zero), np.cov(sim.X, rowvar=False, ddof=0), atol=2e-3)


def test_tiny_sd_is_close_to_zero_sd(sim):
    tiny = np.full_like(sim.X, 1e-9)
    np.testing.assert_allclose(
        nc.corrected_covariance(sim.X, tiny), nc.naive_covariance(sim.X), rtol=1e-12
    )


@pytest.mark.parametrize("scale", [1e3, 1e8])
@pytest.mark.parametrize("estimator", ["corrected", "ml", "factor"])
def test_uninformative_data_give_no_latent_variance(sim, scale, estimator):
    huge = np.full_like(sim.X, scale)
    fit = {
        "corrected": lambda: nc.corrected_covariance(sim.X, huge, psd="clip"),
        "ml": lambda: ml(sim.X, huge),
        "factor": lambda: factor(sim.X, huge),
    }[estimator]
    assert np.abs(fit()).max() < 1e-3


def test_sd_whose_square_overflows_is_rejected(sim):
    with pytest.raises(ValueError, match="too large"):
        nc.corrected_covariance(sim.X, np.full_like(sim.X, 1e200))


def test_negative_sd_is_rejected(sim):
    with pytest.raises(ValueError, match="non-negative"):
        nc.corrected_covariance(sim.X, -sim.sd)


@pytest.mark.parametrize("name", ["X", "sd", "covariates"])
def test_nan_is_rejected_with_the_offending_array_named(sim, name):
    arrays = {"X": sim.X.copy(), "sd": sim.sd.copy(), "covariates": sim.X[:, :1].copy()}
    arrays[name][0, 0] = np.nan
    with pytest.raises(ValueError, match=f"{name} must contain only finite"):
        nc.corrected_covariance(arrays["X"], arrays["sd"], covariates=arrays["covariates"])


def test_fewer_cells_than_features():
    few = nc.simulate_measurement_error(5, 12, random_state=2)
    assert np.linalg.eigvalsh(nc.corrected_covariance(few.X, few.sd))[0] < 0
    assert np.linalg.eigvalsh(nc.corrected_covariance(few.X, few.sd, psd="clip"))[0] > -1e-10
    assert np.linalg.eigvalsh(ml(few.X, few.sd))[0] > 0
    assert np.isfinite(factor(few.X, few.sd)).all()
    with pytest.raises(ValueError, match="n_factors must be smaller than"):
        factor(few.X, few.sd, rank=5)


@pytest.mark.parametrize("error", [0.0, 0.5])
def test_constant_feature(sim, error):
    X = sim.X.copy()
    X[:, 0] = 3.0
    sd = sim.sd.copy()
    sd[:, 0] = error
    raw = nc.corrected_covariance(X, sd)
    assert raw[0, 0] == pytest.approx(-(error**2))
    for covariance in (ml(X, sd), factor(X, sd)):
        assert 0 < covariance[0, 0] < 1e-3
    clipped = nc.corrected_covariance(X, sd, psd="clip")
    correlation = nc.covariance_to_correlation(clipped, min_variance=1e-8, invalid="nan")
    assert np.isnan(correlation[0]).all()


def test_factor_model_rejects_data_without_variation():
    zero = np.zeros((10, 4))
    with pytest.raises(ValueError, match="no variation"):
        factor(zero, zero)


def test_diagonal_error_cov_matches_sd(sim):
    error_cov = np.stack([np.diag(row**2) for row in sim.sd])
    np.testing.assert_allclose(
        nc.corrected_covariance(sim.X, error_cov=error_cov),
        nc.corrected_covariance(sim.X, sim.sd),
        rtol=1e-12,
    )
    np.testing.assert_allclose(ml(sim.X, error_cov=error_cov), ml(sim.X, sim.sd), atol=1e-6)


def test_covariates_remove_a_shared_mean_effect(sim):
    covariate = np.random.default_rng(0).normal(size=(len(sim.X), 1))
    shifted = sim.X + 5 * covariate
    adjusted = nc.corrected_covariance(shifted, sim.sd, covariates=covariate)
    np.testing.assert_allclose(
        adjusted, nc.corrected_covariance(sim.X, sim.sd, covariates=covariate), atol=1e-10
    )
    for fitted in (
        nc.HeteroscedasticGaussianCovariance().fit(shifted, sim.sd, covariates=covariate),
        nc.HeteroscedasticFactorAnalysis(2).fit(shifted, sim.sd, covariates=covariate),
    ):
        np.testing.assert_allclose(fitted.coefficients_[1], 5.0, atol=0.2)


def test_anndata_reports_nan_correlation_for_a_zero_variance_feature(sim):
    ad = pytest.importorskip("anndata")
    X = sim.X.copy()
    X[:, 0] = 3.0
    adata = ad.AnnData(X=X)
    adata.layers["sd"] = np.where(np.arange(6) == 0, 0.0, sim.sd)
    result = nc.from_anndata(adata, sd_layer="sd", method="naive")
    assert np.isnan(result.correlation[0]).all()
    assert np.isfinite(result.correlation[1:, 1:]).all()
