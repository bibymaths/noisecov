"""Check supplied measurement standard deviations against replicate disagreement."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import stats

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class CalibrationResult:
    """Per-feature and pooled calibration of the standard deviations.

    Attributes
    ----------
    sd_scale
        Per feature, the factor by which the supplied ``sd`` would have to be multiplied
        to match the spread between replicates. One means consistent.
    p_value
        Two-sided chi-square p-value per feature, not corrected for multiple features.
    flagged
        ``p_value < alpha / n_features`` (Bonferroni).
    fraction_above_1_96, fraction_above_3
        Tail fractions of standardized differences between the first two replicates,
        pooled over features. Gaussian values are 0.050 and 0.0027.
    max_abs_noise_correlation
        Largest absolute correlation between features of those standardized differences.
        Large values contradict the assumption of independent errors. It is a maximum
        over all pairs, so it grows with the number of features by chance.
    """

    sd_scale: FloatArray
    p_value: FloatArray
    flagged: NDArray[np.bool_]
    fraction_above_1_96: float
    fraction_above_3: float
    max_abs_noise_correlation: float


def check_sd_calibration(
    replicates: ArrayLike,
    sd: ArrayLike,
    *,
    alpha: float = 0.01,
) -> CalibrationResult:
    """Compare supplied standard deviations with the disagreement between replicates.

    Under ``x_crg = z_cg + e_crg`` with independent ``e_crg ~ N(0, sd_crg**2)``, the
    weighted sum of squares about each observation's weighted mean (Cochran's Q) summed
    over observations is chi-square with ``C * (R - 1)`` degrees of freedom.

    Parameters
    ----------
    replicates
        Shape ``(n_observations, n_replicates, n_features)``.
    sd
        Same shape, or ``(n_observations, n_features)`` when replicates share it.

    Notes
    -----
    The check sees only differences between replicates. It **cannot** detect errors
    shared by all replicates of an observation (for example a common preparation or
    batch effect when replicates are re-injections), or anything about observations
    without replicates. A feature that is over-estimated for some observations and
    under-estimated for others can average out. Heavy-tailed errors raise the statistic
    even when the variances are right.
    """
    X = np.asarray(replicates, dtype=np.float64)
    if X.ndim != 3 or X.shape[1] < 2 or X.shape[0] < 3:
        raise ValueError(
            "replicates must have shape (observations, replicates, features) with at "
            "least three observations and two replicates."
        )
    errors = np.asarray(sd, dtype=np.float64)
    if errors.shape == (X.shape[0], X.shape[2]):
        errors = np.broadcast_to(errors[:, None, :], X.shape)
    if errors.shape != X.shape:
        raise ValueError("sd must have the shape of replicates, with or without replicate axis.")
    if not np.all(np.isfinite(X)) or not np.all(np.isfinite(errors)):
        raise ValueError("replicates and sd must be finite.")
    if np.any(errors <= 0):
        raise ValueError("sd must be positive.")
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie in (0, 1).")
    weights = errors**-2
    center = np.sum(weights * X, axis=1, keepdims=True) / weights.sum(axis=1, keepdims=True)
    q = np.sum(weights * (X - center) ** 2, axis=(0, 1))
    degrees = X.shape[0] * (X.shape[1] - 1)
    p_value = 2 * np.minimum(stats.chi2.cdf(q, degrees), stats.chi2.sf(q, degrees))
    p_value = np.minimum(p_value, 1.0)
    z = (X[:, 0] - X[:, 1]) / np.sqrt(errors[:, 0] ** 2 + errors[:, 1] ** 2)
    varying = z[:, z.std(axis=0) > 0]  # a constant column has no correlation
    if varying.shape[1] > 1:
        correlation = np.atleast_2d(np.corrcoef(varying, rowvar=False))
        largest = float(np.max(np.abs(correlation[np.triu_indices(varying.shape[1], 1)])))
    else:
        largest = 0.0
    return CalibrationResult(
        sd_scale=np.sqrt(q / degrees),
        p_value=p_value,
        flagged=p_value < alpha / X.shape[2],
        fraction_above_1_96=float(np.mean(np.abs(z) > 1.96)),
        fraction_above_3=float(np.mean(np.abs(z) > 3)),
        max_abs_noise_correlation=largest,
    )
