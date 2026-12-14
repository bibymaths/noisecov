"""Dense heteroscedastic Gaussian covariance maximum likelihood."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import linalg, optimize

from ._validation import (
    as_dense_2d,
    measurement_variances,
    require_dense_budget,
    require_identified_mean,
    require_observed_features,
    validate_partial,
)
from .correlation import covariance_to_correlation
from .covariance import corrected_covariance
from .preprocessing import prepare_design_matrix
from .psd import repair_covariance

FloatArray = NDArray[np.float64]
# Target size of the temporary stacks built while factorising observation covariances.
_BLOCK_BYTES = 32 * 1024**2


class HeteroscedasticGaussianCovariance:
    """Estimate a dense latent covariance under known observation errors.

    The fitted model is

    ``x_c ~ Normal(q_c @ B, Sigma + D_c)``,

    where ``D_c`` is known and ``Sigma`` is parameterized as
    ``L @ L.T + min_variance * I``. For each proposed ``Sigma``, the mean-model
    coefficients ``B`` are profiled exactly by generalized least squares.

    Parameters
    ----------
    max_iter
        Maximum L-BFGS-B iterations.
    tolerance
        Optimization tolerance.
    min_variance
        Non-negative numerical floor added to the latent covariance.
    fit_intercept
        Include an intercept in the mean model.
    max_dense_bytes
        Guard for dense intermediate allocations.
    verbose
        Pass optimizer progress to SciPy.
    allow_missing
        Treat NaN entries of ``X`` as not measured. Each observation then contributes the
        marginal density of its measured features, and ``sd`` or ``error_cov`` entries
        for unmeasured values are ignored. This assumes values are missing at random.
    """

    def __init__(
        self,
        *,
        max_iter: int = 200,
        tolerance: float = 1e-7,
        min_variance: float = 1e-8,
        fit_intercept: bool = True,
        max_dense_bytes: int = 512 * 1024**2,
        verbose: bool = False,
        allow_missing: bool = False,
    ) -> None:
        if max_iter < 1:
            raise ValueError("max_iter must be positive.")
        if tolerance <= 0:
            raise ValueError("tolerance must be positive.")
        if min_variance < 0:
            raise ValueError("min_variance must be non-negative.")
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.min_variance = min_variance
        self.fit_intercept = fit_intercept
        self.max_dense_bytes = max_dense_bytes
        self.verbose = verbose
        self.allow_missing = allow_missing

    @staticmethod
    def _pack_cholesky(cholesky: FloatArray) -> FloatArray:
        rows, cols = np.tril_indices(cholesky.shape[0])
        values = cholesky[rows, cols].copy()
        diagonal = rows == cols
        values[diagonal] = np.log(np.maximum(values[diagonal], 1e-12))
        return values

    @staticmethod
    def _unpack_cholesky(parameters: FloatArray, n_features: int) -> FloatArray:
        result = np.zeros((n_features, n_features), dtype=np.float64)
        rows, cols = np.tril_indices(n_features)
        result[rows, cols] = parameters
        diagonal = np.diag_indices(n_features)
        result[diagonal] = np.exp(result[diagonal])
        return result

    def _data(
        self,
        X: ArrayLike,
        sd: ArrayLike | None,
        error_cov: ArrayLike | None,
    ) -> tuple[FloatArray, FloatArray | None, FloatArray | None, NDArray[np.bool_] | None]:
        """Validated data, variances and (with ``allow_missing``) the measured mask."""
        if self.allow_missing:
            filled, diagonal, full, observed = validate_partial(
                X, sd, error_cov, max_bytes=self.max_dense_bytes
            )
            return filled, diagonal, full, None if observed.all() else observed
        X_array = as_dense_2d(X, name="X", max_bytes=self.max_dense_bytes)
        diagonal_errors, full_errors = measurement_variances(
            X_array, sd, error_cov, max_bytes=self.max_dense_bytes
        )
        return X_array, diagonal_errors, full_errors, None

    @staticmethod
    def _inverse_cholesky(
        covariance: FloatArray,
        diagonal_errors: FloatArray | None,
        full_errors: FloatArray | None,
        n_observations: int,
        observed: NDArray[np.bool_] | None = None,
    ) -> tuple[FloatArray, FloatArray]:
        """Stack ``inv(chol(Sigma + D_c))`` and the log determinants.

        Observations are processed in blocks so that temporary arrays stay small; the
        returned ``(C, G, G)`` stack satisfies ``(Sigma + D_c)^-1 = W_c.T @ W_c``.
        With ``observed``, the identity holds for the measured block of each
        observation and ``W_c`` has zero rows and columns elsewhere.
        """
        n_features = covariance.shape[0]
        block = max(1, _BLOCK_BYTES // (8 * n_features**2))
        whiteners = np.empty((n_observations, n_features, n_features), dtype=np.float64)
        log_determinants = np.empty(n_observations, dtype=np.float64)
        index = np.arange(n_features)
        for start in range(0, n_observations, block):
            stop = min(start + block, n_observations)
            if diagonal_errors is not None:
                total = np.repeat(covariance[None], stop - start, axis=0)
                total[:, index, index] += diagonal_errors[start:stop]
            else:
                assert full_errors is not None
                total = covariance + full_errors[start:stop]
            if observed is not None:
                # Unmeasured features become independent unit-variance placeholders,
                # which add nothing to the log determinant; they are zeroed below.
                mask = observed[start:stop]
                total *= mask[:, :, None] & mask[:, None, :]
                total[:, index, index] += ~mask
            cholesky = np.linalg.cholesky(total)
            diagonal = np.diagonal(cholesky, axis1=1, axis2=2)
            log_determinants[start:stop] = 2.0 * np.log(diagonal).sum(axis=1)
            whiteners[start:stop] = np.tril(np.linalg.inv(cholesky))
            if observed is not None:
                whiteners[start:stop] *= observed[start:stop][:, None, :]
        return whiteners, log_determinants

    @staticmethod
    def _profile_coefficients(
        X: FloatArray,
        design: FloatArray,
        whiteners: FloatArray,
    ) -> FloatArray:
        """Generalized least squares coefficients given the whitening matrices."""
        n_predictors = design.shape[1]
        n_observations, n_features = X.shape
        if n_predictors == 0:
            return np.empty((0, n_features), dtype=np.float64)
        stacked = whiteners.reshape(n_observations * n_features, n_features)
        normal = np.empty((n_features, n_predictors, n_features, n_predictors))
        for k in range(n_predictors):
            for other in range(k, n_predictors):
                weights = np.repeat(design[:, k] * design[:, other], n_features)
                block = stacked.T @ (stacked * weights[:, None])
                normal[:, k, :, other] = block
                normal[:, other, :, k] = block
        whitened = np.einsum("cij,cj->ci", whiteners, X, optimize=True)
        weighted = np.einsum("cij,ci->cj", whiteners, whitened, optimize=True)
        right = weighted.T @ design
        dimension = n_predictors * n_features
        coefficients = linalg.solve(
            normal.reshape(dimension, dimension),
            right.reshape(dimension),
            assume_a="pos",
            check_finite=False,
        )
        return coefficients.reshape((n_predictors, n_features), order="F")

    def _objective(
        self,
        parameters: FloatArray,
        X: FloatArray,
        design: FloatArray,
        diagonal_errors: FloatArray | None,
        full_errors: FloatArray | None,
        observed: NDArray[np.bool_] | None = None,
    ) -> tuple[float, FloatArray]:
        n_observations, n_features = X.shape
        latent_cholesky = self._unpack_cholesky(parameters, n_features)
        covariance = latent_cholesky @ latent_cholesky.T
        covariance.flat[:: n_features + 1] += self.min_variance

        whiteners, log_determinants = self._inverse_cholesky(
            covariance, diagonal_errors, full_errors, n_observations, observed
        )
        coefficients = self._profile_coefficients(X, design, whiteners)
        fitted = design @ coefficients if design.shape[1] else np.zeros_like(X)
        whitened = np.einsum("cij,cj->ci", whiteners, X - fitted, optimize=True)
        solved = np.einsum("cij,ci->cj", whiteners, whitened, optimize=True)
        n_measured = X.size if observed is None else int(observed.sum())
        negative_log_likelihood = 0.5 * (
            n_measured * np.log(2.0 * np.pi) + log_determinants.sum() + np.sum(whitened**2)
        )
        # sum_c (Sigma + D_c)^-1 is the cross-product of the stacked whiteners.
        stacked = whiteners.reshape(n_observations * n_features, n_features)
        gradient_covariance = 0.5 * (stacked.T @ stacked - solved.T @ solved)

        # The envelope theorem permits differentiating the profiled objective
        # while holding the exact GLS coefficients fixed.
        gradient_cholesky = 2.0 * gradient_covariance @ latent_cholesky
        rows, cols = np.tril_indices(n_features)
        gradient_parameters = gradient_cholesky[rows, cols]
        diagonal = rows == cols
        gradient_parameters[diagonal] *= latent_cholesky[rows[diagonal], cols[diagonal]]
        return (
            float(negative_log_likelihood / n_observations),
            gradient_parameters / n_observations,
        )

    def _pairwise_start(
        self,
        X: FloatArray,
        design: FloatArray,
        diagonal_errors: FloatArray | None,
        full_errors: FloatArray | None,
        observed: NDArray[np.bool_],
    ) -> FloatArray:
        """Starting value from pairwise-available moments, clipped to be positive."""
        counts = observed.sum(axis=0)
        # Remove the mean model first, or covariate effects end up in the start value.
        if design.shape[1]:
            residuals = np.empty_like(X)
            for feature, rows in enumerate(observed.T):
                coefficients = np.linalg.lstsq(design[rows], X[rows, feature], rcond=None)[0]
                residuals[:, feature] = X[:, feature] - design @ coefficients
        else:
            residuals = X
        centered = np.where(observed, residuals, 0.0)
        mask = observed.astype(np.float64)
        moments = centered.T @ centered / np.maximum(mask.T @ mask - 1, 1)
        if diagonal_errors is not None:
            noise = diagonal_errors.sum(axis=0) / counts
        else:
            assert full_errors is not None
            noise = np.einsum("cii->i", full_errors) / counts
        moments[np.diag_indices_from(moments)] -= noise
        return repair_covariance(
            moments, method="clip", min_eigenvalue=max(self.min_variance, 1e-6)
        )

    def fit(
        self,
        X: ArrayLike,
        sd: ArrayLike | None = None,
        *,
        error_cov: ArrayLike | None = None,
        covariates: ArrayLike | None = None,
        initial_covariance: ArrayLike | None = None,
    ) -> HeteroscedasticGaussianCovariance:
        """Fit the heteroscedastic marginal likelihood.

        Supply exactly one of ``sd`` or ``error_cov``. Full measurement-error
        covariance is supported for moderate feature counts.
        """
        X_array, diagonal_errors, full_errors, observed = self._data(X, sd, error_cov)
        n_observations, n_features = X_array.shape
        if n_observations < 2:
            raise ValueError("At least two observations are required.")
        if observed is not None:
            require_observed_features(observed)
        require_dense_budget(
            (n_features, n_features),
            max_bytes=self.max_dense_bytes,
            purpose="fitting dense heteroscedastic covariance",
            arrays=max(8, min(n_observations, 32)),
        )
        design = prepare_design_matrix(
            covariates,
            n_observations=n_observations,
            fit_intercept=self.fit_intercept,
        )
        if design.shape[1] and np.linalg.matrix_rank(design) < design.shape[1]:
            raise ValueError("The mean-model design matrix is rank deficient.")
        if observed is not None:
            require_identified_mean(design, observed)
        if design.shape[1] * n_features > 2_000:
            raise MemoryError(
                "The profiled GLS mean model is too large. Reduce covariates/features "
                "or residualize with a scientifically justified external model."
            )

        if initial_covariance is None and observed is not None:
            initial = self._pairwise_start(X_array, design, diagonal_errors, full_errors, observed)
        elif initial_covariance is None:
            initial = corrected_covariance(
                X_array,
                None if diagonal_errors is None else np.sqrt(diagonal_errors),
                error_cov=full_errors,
                covariates=covariates,
                fit_intercept=self.fit_intercept,
                psd="clip",
                min_eigenvalue=max(self.min_variance, 1e-6),
                max_dense_bytes=self.max_dense_bytes,
            )
        else:
            initial = np.asarray(initial_covariance, dtype=np.float64)
            if initial.shape != (n_features, n_features):
                raise ValueError("initial_covariance has the wrong shape.")
            initial = repair_covariance(
                initial, method="clip", min_eigenvalue=max(self.min_variance, 1e-6)
            )
        initial_cholesky = linalg.cholesky(
            initial + np.eye(n_features) * 1e-8,
            lower=True,
            check_finite=False,
        )
        packed = self._pack_cholesky(initial_cholesky)
        rows, cols = np.tril_indices(n_features)
        bounds = [
            (-20.0, 20.0) if row == col else (None, None)
            for row, col in zip(rows, cols, strict=True)
        ]

        result = optimize.minimize(
            self._objective,
            packed,
            args=(X_array, design, diagonal_errors, full_errors, observed),
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={
                "maxiter": self.max_iter,
                "ftol": self.tolerance,
                "gtol": self.tolerance,
            },
        )
        latent_cholesky = self._unpack_cholesky(result.x, n_features)
        covariance = latent_cholesky @ latent_cholesky.T
        covariance.flat[:: n_features + 1] += self.min_variance

        # Recompute profiled coefficients at the optimum for public attributes.
        whiteners, _ = self._inverse_cholesky(
            covariance, diagonal_errors, full_errors, n_observations, observed
        )
        coefficients = self._profile_coefficients(X_array, design, whiteners)
        fitted = design @ coefficients if design.shape[1] else np.zeros_like(X_array)

        self.n_features_in_ = n_features
        self.n_observations_ = n_observations
        self.design_matrix_ = design
        self.coefficients_ = coefficients
        self.fitted_mean_ = fitted
        self.mean_ = fitted.mean(axis=0)
        self.cholesky_ = latent_cholesky
        self.covariance_ = covariance
        self.correlation_ = covariance_to_correlation(covariance)
        self.negative_log_likelihood_ = float(result.fun * n_observations)
        self.converged_ = bool(result.success)
        self.n_iter_ = int(result.nit)
        self.optimization_result_: optimize.OptimizeResult = result
        return self

    def covariance_standard_errors(
        self,
        X: ArrayLike,
        sd: ArrayLike | None = None,
        *,
        error_cov: ArrayLike | None = None,
        covariates: ArrayLike | None = None,
    ) -> FloatArray:
        """Standard errors of ``covariance_`` from the observed information.

        Pass the data used in :meth:`fit`. The information is computed for the free
        entries of ``Sigma`` with the mean-model coefficients profiled out.

        The values are large-sample approximations that treat ``sd`` as known. When the
        estimate lies at or near the boundary of the positive-definite cone they do not
        apply; a ``RuntimeWarning`` is issued and NaN is returned.
        """
        if not hasattr(self, "covariance_"):
            raise RuntimeError("fit must be called before covariance_standard_errors.")
        X_array, diagonal_errors, full_errors, observed = self._data(X, sd, error_cov)
        n_observations, n_features = X_array.shape
        if n_features != self.n_features_in_:
            raise ValueError("X has a different feature count from the fitted model.")
        require_dense_budget(
            (max(n_observations, n_features**2), n_features, n_features),
            max_bytes=self.max_dense_bytes,
            purpose="computing observed information",
            arrays=4,
        )
        design = prepare_design_matrix(
            covariates, n_observations=n_observations, fit_intercept=self.fit_intercept
        )
        if observed is not None:
            require_identified_mean(design, observed)
        unavailable = np.full((n_features, n_features), np.nan)
        # Unit-free: compare each variance with its total variance, then test the
        # correlation matrix.
        variances = np.diag(self.covariance_)
        if diagonal_errors is not None:
            errors = diagonal_errors
        else:
            assert full_errors is not None
            errors = np.einsum("cii->ci", full_errors)
        noise = errors.sum(axis=0) / (n_observations if observed is None else observed.sum(axis=0))
        floor = np.maximum(10 * self.min_variance, 1e-4 * (variances + noise))
        if np.any(variances <= floor) or np.linalg.eigvalsh(self.correlation_)[0] <= 1e-4:
            warnings.warn(
                "The estimate is at the boundary of the positive-definite cone; "
                "observed-information standard errors do not apply.",
                RuntimeWarning,
                stacklevel=2,
            )
            return unavailable

        whiteners, _ = self._inverse_cholesky(
            self.covariance_, diagonal_errors, full_errors, n_observations, observed
        )
        coefficients = self._profile_coefficients(X_array, design, whiteners)
        fitted = design @ coefficients if design.shape[1] else np.zeros_like(X_array)
        precisions = np.einsum("cki,ckj->cij", whiteners, whiteners, optimize=True)
        scores = np.einsum("cij,cj->ci", precisions, X_array - fitted, optimize=True)

        # Hessian for the G*G entries of Sigma: sum_c (u u' - P/2)_il P_jk.
        flat = precisions.reshape(n_observations, -1)
        middle = np.einsum("ci,cl->cil", scores, scores) - precisions / 2
        hessian = (middle.reshape(n_observations, -1).T @ flat).reshape((n_features,) * 4)
        hessian = hessian.transpose(0, 2, 3, 1).reshape(n_features**2, n_features**2)

        rows, cols = np.tril_indices(n_features)
        duplication = np.zeros((n_features**2, rows.size))
        free = np.arange(rows.size)
        duplication[rows * n_features + cols, free] = 1.0
        duplication[cols * n_features + rows, free] = 1.0
        information = duplication.T @ hessian @ duplication

        if design.shape[1]:
            cross = np.einsum("ck,cim,cj->ijmk", design, precisions, scores, optimize=True)
            cross = duplication.T @ cross.reshape(n_features**2, -1)
            mean_block = np.einsum(
                "cim,ck,cl->ikml", precisions, design, design, optimize=True
            ).reshape(cross.shape[1], cross.shape[1])
            information -= cross @ linalg.solve(mean_block, cross.T, assume_a="pos")

        information = (information + information.T) / 2
        try:
            factor = linalg.cho_factor(information, lower=True)
        except linalg.LinAlgError:
            warnings.warn(
                "The observed information is not positive definite (boundary or "
                "non-converged fit); standard errors do not apply.",
                RuntimeWarning,
                stacklevel=2,
            )
            return unavailable
        variance = np.diag(linalg.cho_solve(factor, np.eye(rows.size)))
        result = np.empty((n_features, n_features))
        result[rows, cols] = result[cols, rows] = np.sqrt(variance)
        return result

    def score(
        self,
        X: ArrayLike,
        sd: ArrayLike | None = None,
        *,
        error_cov: ArrayLike | None = None,
        covariates: ArrayLike | None = None,
    ) -> float:
        """Return mean log likelihood under the fitted covariance.

        Mean-model coefficients are re-profiled for the supplied dataset.
        """
        if not hasattr(self, "covariance_"):
            raise RuntimeError("fit must be called before score.")
        X_array, diagonal_errors, full_errors, observed = self._data(X, sd, error_cov)
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError("X has a different feature count from the fitted model.")
        design = prepare_design_matrix(
            covariates,
            n_observations=X_array.shape[0],
            fit_intercept=self.fit_intercept,
        )
        if observed is not None:
            require_identified_mean(design, observed)
        objective, _ = self._objective(
            self._pack_cholesky(self.cholesky_),
            X_array,
            design,
            diagonal_errors,
            full_errors,
            observed,
        )
        return -objective

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor parameters for estimator interoperability."""
        del deep
        return {
            "max_iter": self.max_iter,
            "tolerance": self.tolerance,
            "min_variance": self.min_variance,
            "fit_intercept": self.fit_intercept,
            "max_dense_bytes": self.max_dense_bytes,
            "verbose": self.verbose,
            "allow_missing": self.allow_missing,
        }
