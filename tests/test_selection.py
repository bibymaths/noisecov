"""Choosing the number of factors by held-out likelihood or BIC."""

from __future__ import annotations

import numpy as np
import pytest

import noisecov as nc


@pytest.fixture(scope="module")
def sim():
    return nc.simulate_measurement_error(
        800, 12, covariance="low_rank", n_factors=3, noise_scale=0.5, random_state=4
    )


def test_factor_score_matches_the_explicit_gaussian_likelihood(sim):
    model = nc.HeteroscedasticFactorAnalysis(2).fit(sim.X, sim.sd)
    expected = 0.0
    for x, s in zip(sim.X, sim.sd, strict=True):
        V = model.covariance_ + np.diag(s**2)
        r = x - model.coefficients_[0]
        expected -= 0.5 * (
            len(x) * np.log(2 * np.pi) + np.linalg.slogdet(V)[1] + r @ np.linalg.solve(V, r)
        )
    assert model.score(sim.X, sim.sd) == pytest.approx(expected / len(sim.X), rel=1e-10)


@pytest.mark.parametrize("method", ["cv", "bic"])
def test_selection_recovers_a_clear_rank(sim, method):
    result = nc.select_n_factors(sim.X, sim.sd, ranks=[1, 2, 3, 4, 5], method=method)
    assert result.n_factors == 3
    assert set(result.scores) == {1, 2, 3, 4, 5}


def test_bic_penalises_parameters(sim):
    result = nc.select_n_factors(sim.X, sim.sd, ranks=[3], method="bic")
    model = nc.HeteroscedasticFactorAnalysis(3).fit(sim.X, sim.sd)
    n, G, K = len(sim.X), 12, 3
    parameters = G * K - K * (K - 1) // 2 + G + G  # loadings, uniquenesses, means
    expected = 2 * model.negative_log_likelihood_ + parameters * np.log(n)
    assert result.scores[3] == pytest.approx(expected)


def test_selection_validates_arguments(sim):
    with pytest.raises(ValueError, match="method"):
        nc.select_n_factors(sim.X, sim.sd, ranks=[1], method="aic")
    with pytest.raises(ValueError, match="ranks"):
        nc.select_n_factors(sim.X, sim.sd, ranks=[])
    with pytest.raises(ValueError, match="folds"):
        nc.select_n_factors(sim.X, sim.sd, ranks=[1], folds=1)


def test_cv_rejects_folds_that_leave_a_single_test_observation():
    sim = nc.simulate_measurement_error(9, 6, random_state=0)
    with pytest.raises(ValueError, match="folds"):
        nc.select_n_factors(sim.X, sim.sd, [1], folds=5)
