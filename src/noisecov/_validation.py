"""Input validation and memory guards."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse

FloatArray = NDArray[np.float64]
FLOAT64 = np.dtype("float64")
# Larger standard deviations overflow float64 once squared and summed.
MAX_SD = 1e150


def dense_nbytes(shape: tuple[int, ...], dtype: np.dtype[Any] = FLOAT64) -> int:
    """Return the bytes required by a dense array without allocating it."""
    return int(np.prod(shape, dtype=np.int64)) * dtype.itemsize


def require_dense_budget(
    shape: tuple[int, ...],
    *,
    max_bytes: int,
    purpose: str,
    arrays: int = 1,
) -> None:
    """Raise before a requested dense allocation exceeds ``max_bytes``."""
    required = dense_nbytes(shape) * arrays
    if required > max_bytes:
        gib = required / 1024**3
        limit = max_bytes / 1024**3
        raise MemoryError(
            f"{purpose} would require about {gib:.2f} GiB for {arrays} dense "
            f"array(s), above the configured {limit:.2f} GiB limit. Select fewer "
            "features or use HeteroscedasticFactorAnalysis."
        )


def as_dense_2d(
    value: Any,
    *,
    name: str,
    max_bytes: int = 512 * 1024**2,
) -> FloatArray:
    """Convert an array-like or sparse matrix to a finite float64 matrix."""
    if sparse.issparse(value):
        require_dense_budget(value.shape, max_bytes=max_bytes, purpose=f"densifying {name}")
        array = value.toarray()
    else:
        array = np.asarray(value)
    if array.ndim != 2:
        raise ValueError(f"{name} must be two-dimensional; got shape {array.shape}.")
    require_dense_budget(array.shape, max_bytes=max_bytes, purpose=f"using {name}")
    result = np.asarray(array, dtype=np.float64)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain only finite values.")
    return result


def validate_X_sd(
    X: Any,
    sd: Any,
    *,
    max_bytes: int = 512 * 1024**2,
) -> tuple[FloatArray, FloatArray]:
    """Validate a cells-by-features matrix and matching standard deviations."""
    X_array = as_dense_2d(X, name="X", max_bytes=max_bytes)
    sd_array = as_dense_2d(sd, name="sd", max_bytes=max_bytes)
    if X_array.shape != sd_array.shape:
        raise ValueError(
            f"X and sd must have the same shape; got {X_array.shape} and {sd_array.shape}."
        )
    if X_array.shape[0] < 2:
        raise ValueError("At least two observations are required.")
    if X_array.shape[1] < 1:
        raise ValueError("At least one feature is required.")
    if np.any(sd_array < 0):
        raise ValueError("sd must be non-negative.")
    if np.any(sd_array > MAX_SD):
        raise ValueError(f"sd values above {MAX_SD:g} are too large to square.")
    return X_array, sd_array


def validate_error_covariance(
    error_cov: Any,
    *,
    n_observations: int,
    n_features: int,
    max_bytes: int = 512 * 1024**2,
    symmetry_tolerance: float = 1e-8,
) -> FloatArray:
    """Validate full per-observation measurement-error covariance matrices."""
    require_dense_budget(
        (n_observations, n_features, n_features),
        max_bytes=max_bytes,
        purpose="using error_cov",
    )
    value = np.asarray(error_cov, dtype=np.float64)
    expected = (n_observations, n_features, n_features)
    if value.shape != expected:
        raise ValueError(f"error_cov must have shape {expected}; got {value.shape}.")
    if not np.all(np.isfinite(value)):
        raise ValueError("error_cov must contain only finite values.")
    if not np.allclose(value, np.swapaxes(value, 1, 2), atol=symmetry_tolerance, rtol=0):
        raise ValueError("Each error_cov matrix must be symmetric.")
    for index, matrix in enumerate(value):
        if np.linalg.eigvalsh(matrix)[0] < -symmetry_tolerance:
            raise ValueError(f"error_cov[{index}] is not positive semidefinite.")
    return value


def measurement_variances(
    X: FloatArray,
    sd: Any | None,
    error_cov: Any | None,
    *,
    max_bytes: int,
) -> tuple[FloatArray | None, FloatArray | None]:
    """Validate exactly one diagonal or full measurement-error representation."""
    if (sd is None) == (error_cov is None):
        raise ValueError("Provide exactly one of sd or error_cov.")
    if sd is not None:
        _, sd_array = validate_X_sd(X, sd, max_bytes=max_bytes)
        return sd_array**2, None
    full = validate_error_covariance(
        error_cov,
        n_observations=X.shape[0],
        n_features=X.shape[1],
        max_bytes=max_bytes,
    )
    return None, full


def validate_partial(
    X: Any,
    sd: Any | None,
    error_cov: Any | None,
    *,
    max_bytes: int,
) -> tuple[FloatArray, FloatArray | None, FloatArray | None, NDArray[np.bool_]]:
    """Validate data in which NaN entries of ``X`` mark values that were not measured.

    Returns ``X`` with zeros at unmeasured entries, the diagonal variances or full
    covariances with those entries zeroed, and the boolean mask of measured entries.
    """
    if (sd is None) == (error_cov is None):
        raise ValueError("Provide exactly one of sd or error_cov.")
    array = np.asarray(X.toarray() if sparse.issparse(X) else X, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError(f"X must be two-dimensional; got shape {array.shape}.")
    require_dense_budget(array.shape, max_bytes=max_bytes, purpose="using X")
    observed = ~np.isnan(array)
    filled = as_dense_2d(np.where(observed, array, 0.0), name="X", max_bytes=max_bytes)
    if sd is not None:
        errors = np.asarray(sd.toarray() if sparse.issparse(sd) else sd, dtype=np.float64)
        if errors.shape == array.shape:
            errors = np.where(observed, errors, 0.0)
        _, checked = validate_X_sd(filled, errors, max_bytes=max_bytes)
        return filled, checked**2, None, observed
    full = np.asarray(error_cov, dtype=np.float64)
    if full.shape == (*array.shape, array.shape[1]):
        full = np.where(observed[:, :, None] & observed[:, None, :], full, 0.0)
    full = validate_error_covariance(
        full, n_observations=array.shape[0], n_features=array.shape[1], max_bytes=max_bytes
    )
    return filled, None, full, observed


def require_observed_features(observed: NDArray[np.bool_]) -> None:
    """Every feature must be measured often enough to have a mean and a variance."""
    rare = np.flatnonzero(observed.sum(axis=0) < 2)
    if rare.size:
        raise ValueError(
            f"Every feature must be measured in at least two observations; see {rare.tolist()}."
        )


def require_identified_mean(design: FloatArray, observed: NDArray[np.bool_]) -> None:
    """Every mean-model coefficient must be estimable from each feature's measured rows."""
    if not design.shape[1]:
        return
    patterns, inverse = np.unique(observed.T, axis=0, return_inverse=True)
    deficient = np.array(
        [np.linalg.matrix_rank(design[rows]) < design.shape[1] for rows in patterns]
    )
    features = np.flatnonzero(deficient[inverse.ravel()])
    if features.size:
        raise ValueError(
            "The mean model cannot be estimated from the measured values of features "
            f"{features.tolist()}."
        )
