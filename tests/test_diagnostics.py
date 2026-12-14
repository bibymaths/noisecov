"""Replicate-based check of supplied standard deviations."""

from __future__ import annotations

import numpy as np
import pytest

import noisecov as nc


def replicates(C=2_000, R=3, G=4, seed=0):
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=(C, 1, G))
    sd = rng.uniform(0.3, 1.2, size=(C, R, G))
    return latent + rng.normal(size=sd.shape) * sd, sd, rng


def test_correct_error_bars_are_not_flagged():
    X, sd, _ = replicates()
    result = nc.check_sd_calibration(X, sd)
    np.testing.assert_allclose(result.sd_scale, 1.0, atol=0.03)
    assert not result.flagged.any()
    assert result.fraction_above_1_96 == pytest.approx(0.05, abs=0.01)


@pytest.mark.parametrize("factor", [0.5, 2.0])
def test_scaled_error_bars_are_flagged_with_the_right_scale(factor):
    X, sd, _ = replicates()
    result = nc.check_sd_calibration(X, factor * sd)
    np.testing.assert_allclose(result.sd_scale, 1 / factor, rtol=0.05)
    assert result.flagged.all()


def test_only_the_miscalibrated_feature_is_flagged():
    X, sd, _ = replicates()
    wrong = sd.copy()
    wrong[:, :, 2] *= 0.7
    result = nc.check_sd_calibration(X, wrong)
    assert result.flagged.tolist() == [False, False, True, False]


def test_error_shared_by_all_replicates_is_invisible():
    """A documented blind spot: replicate differences cancel a common error."""
    X, sd, rng = replicates()
    shifted = X + rng.normal(scale=2.0, size=(len(X), 1, X.shape[2]))
    np.testing.assert_allclose(
        nc.check_sd_calibration(shifted, sd).sd_scale,
        nc.check_sd_calibration(X, sd).sd_scale,
    )


def test_correlated_noise_shows_up_between_features():
    X, sd, rng = replicates()
    independent = nc.check_sd_calibration(X, sd).max_abs_noise_correlation
    common = rng.normal(size=(len(X), 3, 1))
    correlated = nc.check_sd_calibration(X + common * sd, np.sqrt(2) * sd)
    assert independent < 0.1 < 0.3 < correlated.max_abs_noise_correlation


def test_one_sd_per_observation_is_broadcast_over_replicates():
    X, sd, _ = replicates()
    shared = sd[:, 0]
    np.testing.assert_array_equal(
        nc.check_sd_calibration(X, shared).sd_scale,
        nc.check_sd_calibration(X, np.repeat(shared[:, None], 3, axis=1)).sd_scale,
    )


def test_invalid_input():
    X, sd, _ = replicates(C=20)
    with pytest.raises(ValueError, match="replicates"):
        nc.check_sd_calibration(X[:, :1], sd[:, :1])
    with pytest.raises(ValueError, match="positive"):
        nc.check_sd_calibration(X, 0 * sd)
    with pytest.raises(ValueError, match="shape"):
        nc.check_sd_calibration(X, sd[:, :2])


def test_identical_replicates_of_one_feature_do_not_hide_other_correlations():
    rng = np.random.default_rng(0)
    replicates = rng.standard_normal((200, 2, 3))
    replicates[:, :, 1] += replicates[:, :, 0]
    replicates[:, 1, 2] = replicates[:, 0, 2]
    result = nc.check_sd_calibration(replicates, np.ones_like(replicates))
    assert result.max_abs_noise_correlation > 0.5
