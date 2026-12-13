"""Bootstrap uncertainty for latent covariance estimates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ._validation import as_dense_2d, measurement_variances
from .covariance import corrected_covariance
from .psd import repair_covariance

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class BootstrapResult:
    """Point estimate with element-wise bootstrap standard errors and intervals."""

    estimate: FloatArray
    standard_error: FloatArray
    lower: FloatArray
    upper: FloatArray
    resamples: FloatArray


def bootstrap_covariance(
    X: ArrayLike,
    sd: ArrayLike | None = None,
    *,
    error_cov: ArrayLike | None = None,
    estimator: Callable[..., ArrayLike] = corrected_covariance,
    method: Literal["nonparametric", "parametric"] = "nonparametric",
    n_resamples: int = 200,
    level: float = 0.95,
    random_state: int = 0,
) -> BootstrapResult:
    """Bootstrap a latent covariance estimator.

    Parameters
    ----------
    X, sd, error_cov
        As for the estimators; supply exactly one of ``sd`` or ``error_cov``.
    estimator
        Called as ``estimator(X, sd)`` or ``estimator(X, error_cov=error_cov)`` and
        returning a ``(G, G)`` matrix. For maximum likelihood use
        ``lambda X, sd: HeteroscedasticGaussianCovariance().fit(X, sd).covariance_``.
    method
        ``"nonparametric"`` resamples observations together with their errors.
        ``"parametric"`` keeps each observation's error covariance and simulates from
        the Gaussian model with a common mean and the PSD-clipped point estimate.
    level
        Coverage targeted by the percentile interval. Actual coverage can be lower; see
        ``docs/uncertainty.md``.

    Notes
    -----
    Both methods treat ``sd`` as known, so they do not include uncertainty in the error
    bars. Neither supports covariates.
    """
    if method not in {"nonparametric", "parametric"}:
        raise ValueError("method must be 'nonparametric' or 'parametric'.")
    if n_resamples < 2:
        raise ValueError("n_resamples must be at least two.")
    if not 0 < level < 1:
        raise ValueError("level must lie in (0, 1).")
    X_array = as_dense_2d(X, name="X")
    variances, full = measurement_variances(X_array, sd, error_cov, max_bytes=512 * 1024**2)
    sd_array = None if variances is None else np.sqrt(variances)

    def apply(data: FloatArray, rows: NDArray[np.intp] | slice) -> FloatArray:
        if sd_array is not None:
            return np.asarray(estimator(data, sd_array[rows]), dtype=np.float64)
        assert full is not None
        return np.asarray(estimator(data, error_cov=full[rows]), dtype=np.float64)

    n_observations, n_features = X_array.shape
    estimate = apply(X_array, slice(None))
    rng = np.random.default_rng(random_state)
    if method == "parametric":
        latent = repair_covariance(estimate, method="clip")
        mean = X_array.mean(axis=0)
        if full is not None:
            values, vectors = np.linalg.eigh(full)
            error_root = vectors * np.sqrt(np.clip(values, 0, None))[:, None, :]
    resamples = np.empty((n_resamples, n_features, n_features))
    for index in range(n_resamples):
        if method == "nonparametric":
            rows = np.asarray(rng.integers(n_observations, size=n_observations), dtype=np.intp)
            resamples[index] = apply(X_array[rows], rows)
        else:
            simulated = rng.multivariate_normal(mean, latent, size=n_observations)
            noise = rng.standard_normal(X_array.shape)
            if sd_array is not None:
                simulated += noise * sd_array
            else:
                simulated += np.einsum("cij,cj->ci", error_root, noise)
            resamples[index] = apply(simulated, slice(None))
    tail = 100 * (1 - level) / 2
    lower, upper = np.percentile(resamples, [tail, 100 - tail], axis=0)
    return BootstrapResult(estimate, resamples.std(axis=0, ddof=1), lower, upper, resamples)
