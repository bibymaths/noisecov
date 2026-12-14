"""Missing measurements are handled by marginalising over them, observation by observation."""

from __future__ import annotations

import numpy as np
import pytest

import noisecov as nc

ML = nc.HeteroscedasticGaussianCovariance
FA = nc.HeteroscedasticFactorAnalysis


@pytest.fixture(scope="module")
def sim():
    return nc.simulate_measurement_error(600, 5, random_state=7)


def punch(X, sd, fraction=0.15, seed=1):
    missing = np.random.default_rng(seed).random(X.shape) < fraction
    X, sd = X.copy(), sd.copy()
    X[missing] = np.nan
    sd[missing] = np.nan  # an error bar for a value that was never measured is ignored
    return X, sd


def marginal_nll(X, sd, Sigma, mean):
    total = 0.0
    for x, s in zip(X, sd, strict=True):
        o = np.isfinite(x)
        if not o.any():
            continue
        V = Sigma[np.ix_(o, o)] + np.diag(s[o] ** 2)
        r = x[o] - mean[o]
        total += 0.5 * (
            o.sum() * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + r @ np.linalg.solve(V, r)
        )
    return total


@pytest.mark.parametrize("estimator", [ML(), FA(2)])
def test_missing_values_are_rejected_unless_requested(sim, estimator):
    X, sd = punch(sim.X, sim.sd)
    with pytest.raises(ValueError, match="finite"):
        estimator.fit(X, sd)


def test_option_changes_nothing_on_complete_data(sim):
    for cls, args in ((ML, ()), (FA, (2,))):
        plain = cls(*args).fit(sim.X, sim.sd)
        optional = cls(*args, allow_missing=True).fit(sim.X, sim.sd)
        np.testing.assert_allclose(optional.covariance_, plain.covariance_, rtol=1e-10)
        assert optional.negative_log_likelihood_ == pytest.approx(
            plain.negative_log_likelihood_, rel=1e-12
        )


@pytest.mark.parametrize("model", [ML(allow_missing=True), FA(2, allow_missing=True)])
def test_likelihood_is_the_sum_of_observed_marginals(sim, model):
    X, sd = punch(sim.X, sim.sd)
    X[0] = np.nan  # an observation with nothing measured contributes nothing
    model.fit(X, sd)
    expected = marginal_nll(X, sd, model.covariance_, model.coefficients_[0])
    assert model.negative_log_likelihood_ == pytest.approx(expected, rel=1e-8)
    assert model.score(X, sd) == pytest.approx(-expected / len(X), rel=1e-6)


def test_ml_solution_is_stationary_for_the_observed_marginals(sim):
    X, sd = punch(sim.X, sim.sd)
    model = ML(allow_missing=True, tolerance=1e-12, max_iter=2_000).fit(X, sd)
    Sigma, mean = model.covariance_, model.coefficients_[0]
    step = 1e-5
    for i, j in zip(*np.tril_indices(5), strict=True):
        delta = np.zeros((5, 5))
        delta[i, j] = delta[j, i] = step
        slope = (
            marginal_nll(X, sd, Sigma + delta, mean) - marginal_nll(X, sd, Sigma - delta, mean)
        ) / (2 * step)
        assert abs(slope) / len(X) < 2e-3
    for g in range(5):
        delta = np.eye(5)[g] * step
        slope = (
            marginal_nll(X, sd, Sigma, mean + delta) - marginal_nll(X, sd, Sigma, mean - delta)
        ) / (2 * step)
        assert abs(slope) / len(X) < 1e-4


@pytest.mark.parametrize("model", [ML(allow_missing=True), FA(2, allow_missing=True)])
def test_random_missingness_stays_close_to_the_complete_data_fit(sim, model):
    complete = type(model)(*((2,) if isinstance(model, FA) else ())).fit(sim.X, sim.sd)
    X, sd = punch(sim.X, sim.sd, fraction=0.1)
    partial = model.fit(X, sd)
    assert nc.relative_frobenius_error(partial.covariance_, complete.covariance_) < 0.12


def test_full_error_covariance_uses_the_observed_block(sim):
    X, sd = punch(sim.X, sim.sd)
    error_cov = np.stack([np.diag(np.nan_to_num(row) ** 2) for row in sd])
    np.testing.assert_allclose(
        ML(allow_missing=True).fit(X, error_cov=error_cov).covariance_,
        ML(allow_missing=True).fit(X, sd).covariance_,
        atol=1e-6,
    )


def test_standard_errors_accept_missing_values(sim):
    X, sd = punch(sim.X, sim.sd)
    model = ML(allow_missing=True).fit(X, sd)
    partial = model.covariance_standard_errors(X, sd)
    complete = ML().fit(sim.X, sim.sd).covariance_standard_errors(sim.X, sim.sd)
    assert np.all(partial > complete * 0.95)


@pytest.mark.parametrize("model", [ML(allow_missing=True), FA(2, allow_missing=True)])
def test_a_feature_never_measured_is_an_error(sim, model):
    X, sd = sim.X.copy(), sim.sd.copy()
    X[:, 1] = np.nan
    with pytest.raises(ValueError, match="at least two"):
        model.fit(X, sd)


def test_missing_sd_for_a_measured_value_is_an_error(sim):
    sd = sim.sd.copy()
    sd[3, 2] = np.nan
    with pytest.raises(ValueError, match="sd must contain only finite"):
        ML(allow_missing=True).fit(sim.X, sd)


def test_factor_scores_of_an_unmeasured_observation_are_the_prior(sim):
    model = FA(2, allow_missing=True).fit(sim.X, sim.sd)
    empty = np.full((2, 5), np.nan)
    np.testing.assert_array_equal(model.transform(empty, sd=empty), 0.0)


def test_factor_likelihood_never_decreases(sim):
    X, sd = punch(sim.X, sim.sd)
    history = FA(2, allow_missing=True, tolerance=1e-10).fit(X, sd).log_likelihood_history_
    assert np.all(np.diff(history) <= 1e-6 * np.abs(history[:-1]))


def test_covariate_effect_does_not_leak_into_the_start_value():
    sim = nc.simulate_measurement_error(600, 5, random_state=7)
    q = np.random.default_rng(0).normal(size=(600, 1))
    X = sim.X + 1000.0 * q
    complete = nc.HeteroscedasticGaussianCovariance().fit(X, sim.sd, covariates=q)
    partial = X.copy()
    partial[0, 0] = np.nan
    missing = nc.HeteroscedasticGaussianCovariance(allow_missing=True).fit(
        partial, sim.sd, covariates=q
    )
    np.testing.assert_allclose(missing.covariance_, complete.covariance_, atol=0.02)


@pytest.mark.parametrize(
    "model",
    [
        nc.HeteroscedasticGaussianCovariance(allow_missing=True),
        nc.HeteroscedasticFactorAnalysis(1, allow_missing=True),
    ],
)
def test_unidentified_mean_coefficient_is_an_error(model):
    sim = nc.simulate_measurement_error(60, 4, random_state=1)
    group = np.repeat([0.0, 1.0], 30)[:, None]
    X = sim.X.copy()
    X[:30, 2] = np.nan  # feature 2 is only measured in the second group
    with pytest.raises(ValueError, match=r"mean model.*\[2\]"):
        model.fit(X, sim.sd, covariates=group)


def test_dense_score_names_a_feature_the_scored_batch_never_measures():
    sim = nc.simulate_measurement_error(100, 4, random_state=2)
    model = nc.HeteroscedasticGaussianCovariance(allow_missing=True).fit(sim.X, sim.sd)
    batch = sim.X[:20].copy()
    batch[:, 1] = np.nan
    with pytest.raises(ValueError, match=r"mean model.*\[1\]"):
        model.score(batch, sim.sd[:20])
    with pytest.raises(ValueError, match=r"mean model.*\[1\]"):
        model.covariance_standard_errors(batch, sim.sd[:20])
