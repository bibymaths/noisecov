"""Scalable heteroscedastic Gaussian factor analysis."""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize
from scipy.sparse.linalg import svds

from ._validation import (
    require_dense_budget,
    require_identified_mean,
    require_observed_features,
    validate_partial,
    validate_X_sd,
)
from .correlation import covariance_to_correlation
from .preprocessing import prepare_design_matrix

FloatArray = NDArray[np.float64]


class HeteroscedasticFactorAnalysis:
    """Low-rank latent covariance with known element-wise measurement errors.

    The model is

    ``x_c = q_c B + L f_c + eta_c + epsilon_c``

    with ``f_c ~ N(0, I)``, ``eta_c ~ N(0, diag(psi))`` and known
    ``epsilon_c ~ N(0, diag(sd[c] ** 2))``. Consequently the latent covariance
    is ``L @ L.T + diag(psi)``. Fitting uses an expectation/conditional-
    maximization algorithm and only solves ``n_factors x n_factors`` systems
    in the E-step.
    """

    def __init__(
        self,
        n_factors: int = 10,
        *,
        max_iter: int = 200,
        tolerance: float = 1e-5,
        min_noise_variance: float = 1e-6,
        fit_intercept: bool = True,
        random_state: int = 0,
        max_dense_bytes: int = 512 * 1024**2,
        verbose: bool = False,
        allow_missing: bool = False,
    ) -> None:
        if n_factors < 1:
            raise ValueError("n_factors must be positive.")
        if max_iter < 1:
            raise ValueError("max_iter must be positive.")
        if tolerance <= 0 or min_noise_variance <= 0:
            raise ValueError("tolerance and min_noise_variance must be positive.")
        self.n_factors = n_factors
        self.max_iter = max_iter
        self.tolerance = tolerance
        self.min_noise_variance = min_noise_variance
        self.fit_intercept = fit_intercept
        self.random_state = random_state
        self.max_dense_bytes = max_dense_bytes
        self.verbose = verbose
        self.allow_missing = allow_missing

    def _data(
        self, X: ArrayLike, sd: ArrayLike
    ) -> tuple[FloatArray, FloatArray, NDArray[np.bool_] | None]:
        """Validated data and, with ``allow_missing``, the mask of measured entries."""
        if not self.allow_missing:
            return (*validate_X_sd(X, sd, max_bytes=self.max_dense_bytes), None)
        filled, variances, _, observed = validate_partial(
            X, sd, None, max_bytes=self.max_dense_bytes
        )
        assert variances is not None
        return filled, np.sqrt(variances), None if observed.all() else observed

    @staticmethod
    def _e_step(
        residuals: FloatArray,
        sd: FloatArray,
        loadings: FloatArray,
        noise_variance: FloatArray,
        observed: NDArray[np.bool_] | None = None,
    ) -> tuple[FloatArray, FloatArray, float]:
        _, n_features = residuals.shape
        n_factors = loadings.shape[1]
        residual_variance = sd**2 + noise_variance[None, :]
        inverse_variance = 1.0 / residual_variance
        log_variance = np.log(residual_variance)
        n_measured = np.full(residuals.shape[0], n_features)
        if observed is not None:
            inverse_variance = np.where(observed, inverse_variance, 0.0)
            log_variance = np.where(observed, log_variance, 0.0)
            n_measured = observed.sum(axis=1)
        weighted_loadings = inverse_variance[:, :, None] * loadings[None, :, :]
        posterior_precision = np.eye(n_factors)[None, :, :] + np.einsum(
            "gk,cgl->ckl", loadings, weighted_loadings, optimize=True
        )
        right = np.einsum(
            "cg,cgk,cg->ck", residuals, weighted_loadings, np.ones_like(residuals), optimize=True
        )
        posterior_mean = np.linalg.solve(posterior_precision, right[..., None])[..., 0]
        identity = np.broadcast_to(np.eye(n_factors), posterior_precision.shape)
        posterior_covariance = np.linalg.solve(posterior_precision, identity)
        second_moment = posterior_covariance + np.einsum(
            "ck,cl->ckl", posterior_mean, posterior_mean, optimize=True
        )

        cholesky = np.linalg.cholesky(posterior_precision)
        logdet = log_variance.sum(axis=1) + 2.0 * np.log(
            np.diagonal(cholesky, axis1=1, axis2=2)
        ).sum(axis=1)
        quadratic_base = np.sum(residuals**2 * inverse_variance, axis=1)
        quadratic_reduction = np.sum(right * posterior_mean, axis=1)
        negative_log_likelihood = 0.5 * np.sum(
            n_measured * np.log(2.0 * np.pi) + logdet + quadratic_base - quadratic_reduction
        )
        return posterior_mean, second_moment, float(negative_log_likelihood)

    def _initialize(
        self,
        X: FloatArray,
        sd: FloatArray,
        design: FloatArray,
        observed: NDArray[np.bool_] | None = None,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        measured = np.ones(X.shape, dtype=bool) if observed is None else observed
        coefficients = np.empty((design.shape[1], X.shape[1]))
        if design.shape[1] and observed is None:
            coefficients = np.linalg.lstsq(design, X, rcond=None)[0]
        elif design.shape[1]:
            for feature, rows in enumerate(measured.T):
                coefficients[:, feature] = np.linalg.lstsq(
                    design[rows], X[rows, feature], rcond=None
                )[0]
        residuals = X - design @ coefficients if design.shape[1] else X.copy()
        residuals = np.where(measured, residuals, 0.0)
        if np.abs(residuals).max() <= 1e-12 * max(1.0, float(np.abs(X).max())):
            raise ValueError("X has no variation left after removing the mean model.")
        scaled = residuals / np.sqrt(max(X.shape[0] - 1, 1))
        # Truncated SVD avoids ever forming G x G during initialization.
        _, singular_values, right_vectors = svds(
            scaled,
            k=self.n_factors,
            which="LM",
            random_state=self.random_state,
        )
        order = np.argsort(singular_values)[::-1]
        singular_values = singular_values[order]
        right_vectors = right_vectors[order]
        average_measurement_variance = float(np.mean(sd[measured] ** 2))
        latent_values = np.maximum(
            singular_values**2 - average_measurement_variance,
            self.min_noise_variance,
        )
        loadings = right_vectors.T * np.sqrt(latent_values)
        if observed is None:
            corrected_variance = np.var(residuals, axis=0, ddof=1) - np.mean(sd**2, axis=0)
        else:
            spread = np.nanvar(np.where(measured, residuals, np.nan), axis=0, ddof=1)
            corrected_variance = spread - np.sum(sd**2, axis=0) / measured.sum(axis=0)
        noise_variance = np.maximum(
            corrected_variance - np.sum(loadings**2, axis=1), self.min_noise_variance
        )
        return coefficients, loadings, noise_variance

    def fit(
        self,
        X: ArrayLike,
        sd: ArrayLike,
        *,
        covariates: ArrayLike | None = None,
    ) -> HeteroscedasticFactorAnalysis:
        """Fit the factor model to cells-by-features measurements and errors."""
        X_array, sd_array, observed = self._data(X, sd)
        if observed is not None:
            require_observed_features(observed)
        n_observations, n_features = X_array.shape
        if self.n_factors >= min(n_features, n_observations):
            raise ValueError(
                "n_factors must be smaller than n_features and the number of observations."
            )
        require_dense_budget(
            (n_observations, self.n_factors, self.n_factors),
            max_bytes=self.max_dense_bytes,
            purpose="storing factor posterior moments",
            arrays=2,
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
        coefficients, loadings, noise_variance = self._initialize(
            X_array, sd_array, design, observed
        )
        history: list[float] = []
        converged = False

        for iteration in range(self.max_iter):
            fitted_mean = design @ coefficients if design.shape[1] else np.zeros_like(X_array)
            residuals = X_array - fitted_mean
            factor_mean, factor_second, negative_log_likelihood = self._e_step(
                residuals, sd_array, loadings, noise_variance, observed
            )
            history.append(negative_log_likelihood)
            if self.verbose:
                print(f"iteration={iteration + 1} nll={negative_log_likelihood:.6f}")
            if iteration > 0:
                change = abs(history[-2] - history[-1]) / max(abs(history[-2]), 1.0)
                if change < self.tolerance:
                    converged = True
                    break

            # Conditional maximization of each feature's regression on the
            # observed covariates and latent factor moments.
            for feature in range(n_features):
                weights = 1.0 / (noise_variance[feature] + sd_array[:, feature] ** 2)
                if observed is not None:
                    weights = np.where(observed[:, feature], weights, 0.0)
                p = design.shape[1]
                normal = np.zeros((p + self.n_factors, p + self.n_factors))
                right = np.zeros(p + self.n_factors)
                if p:
                    normal[:p, :p] = design.T @ (weights[:, None] * design)
                    cross = design.T @ (weights[:, None] * factor_mean)
                    normal[:p, p:] = cross
                    normal[p:, :p] = cross.T
                    right[:p] = design.T @ (weights * X_array[:, feature])
                normal[p:, p:] = np.einsum("c,cij->ij", weights, factor_second, optimize=True)
                right[p:] = factor_mean.T @ (weights * X_array[:, feature])
                ridge = np.eye(p + self.n_factors) * 1e-10
                solution = np.linalg.solve(normal + ridge, right)
                if p:
                    coefficients[:, feature] = solution[:p]
                loadings[feature] = solution[p:]

            fitted_mean = design @ coefficients if design.shape[1] else np.zeros_like(X_array)
            centered = X_array - fitted_mean
            for feature in range(n_features):
                loading = loadings[feature]
                expected_residual_square = (
                    centered[:, feature] ** 2
                    - 2.0 * centered[:, feature] * (factor_mean @ loading)
                    + np.einsum("i,cij,j->c", loading, factor_second, loading, optimize=True)
                )
                measurement_variance = sd_array[:, feature] ** 2
                if observed is not None:
                    rows = observed[:, feature]
                    measurement_variance = measurement_variance[rows]
                    expected_residual_square = expected_residual_square[rows]

                def uniqueness_objective(
                    value: float,
                    measurement: FloatArray = measurement_variance,
                    expected: FloatArray = expected_residual_square,
                    reference: float = float(noise_variance[feature]),
                ) -> float:
                    # Measured relative to the current value: the absolute objective
                    # loses all dependence on ``value`` to rounding when sd is huge.
                    total = value + measurement
                    base = reference + measurement
                    change = value - reference
                    return float(
                        0.5 * np.sum(np.log1p(change / base) - expected * change / (base * total))
                    )

                upper = max(
                    float(
                        np.var(
                            centered[:, feature]
                            if observed is None
                            else centered[observed[:, feature], feature]
                        )
                        * 10.0
                    ),
                    float(noise_variance[feature] * 10.0),
                    self.min_noise_variance * 100.0,
                )
                update = optimize.minimize_scalar(
                    uniqueness_objective,
                    bounds=(self.min_noise_variance, upper),
                    method="bounded",
                    options={"xatol": self.tolerance * 0.1},
                )
                noise_variance[feature] = max(float(update.x), self.min_noise_variance)

        fitted_mean = design @ coefficients if design.shape[1] else np.zeros_like(X_array)
        factor_mean, factor_second, final_nll = self._e_step(
            X_array - fitted_mean, sd_array, loadings, noise_variance, observed
        )
        if not history or final_nll != history[-1]:
            history.append(final_nll)
        if len(history) > 1:
            final_change = abs(history[-2] - history[-1]) / max(abs(history[-2]), 1.0)
            converged = converged or final_change < self.tolerance

        self.n_features_in_ = n_features
        self.n_observations_ = n_observations
        self.design_matrix_ = design
        self.coefficients_ = coefficients
        self.fitted_mean_ = fitted_mean
        self.mean_ = fitted_mean.mean(axis=0)
        self.loadings_ = loadings
        self.noise_variance_ = noise_variance
        self.factor_scores_ = factor_mean
        self.factor_second_moment_ = factor_second
        self.negative_log_likelihood_ = final_nll
        self.log_likelihood_history_ = np.asarray(history)
        self.converged_ = converged
        self.n_iter_ = len(history) - 1
        self._covariance_cache: FloatArray | None = None
        return self

    @property
    def covariance_(self) -> FloatArray:
        """Dense latent covariance, allocated lazily with a memory guard."""
        if not hasattr(self, "loadings_"):
            raise RuntimeError("fit must be called before covariance_ is available.")
        require_dense_budget(
            (self.n_features_in_, self.n_features_in_),
            max_bytes=self.max_dense_bytes,
            purpose="materializing factor-model covariance",
            arrays=1,
        )
        if self._covariance_cache is None:
            covariance = self.loadings_ @ self.loadings_.T
            covariance.flat[:: self.n_features_in_ + 1] += self.noise_variance_
            self._covariance_cache = covariance
        return self._covariance_cache.copy()

    @property
    def correlation_(self) -> FloatArray:
        """Dense latent correlation, allocated on request."""
        return covariance_to_correlation(self.covariance_)

    def score(
        self,
        X: ArrayLike,
        sd: ArrayLike,
        *,
        covariates: ArrayLike | None = None,
    ) -> float:
        """Return the mean log likelihood of observations under the fitted model.

        The fitted mean-model coefficients are used unchanged, so this is a true
        held-out score for observations that were not used in fitting. (The dense
        model's ``score`` instead re-estimates the coefficients on the scored data.)
        """
        if not hasattr(self, "loadings_"):
            raise RuntimeError("fit must be called before score.")
        X_array, sd_array, observed = self._data(X, sd)
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError("X has a different feature count from the fitted model.")
        design = prepare_design_matrix(
            covariates,
            n_observations=X_array.shape[0],
            fit_intercept=self.fit_intercept,
        )
        if design.shape[1] != self.coefficients_.shape[0]:
            raise ValueError("covariates do not match the fitted mean model.")
        fitted = design @ self.coefficients_ if design.shape[1] else np.zeros_like(X_array)
        _, _, negative_log_likelihood = self._e_step(
            X_array - fitted, sd_array, self.loadings_, self.noise_variance_, observed
        )
        return -negative_log_likelihood / X_array.shape[0]

    def transform(
        self,
        X: ArrayLike,
        *,
        sd: ArrayLike,
        covariates: ArrayLike | None = None,
    ) -> FloatArray:
        """Return posterior factor means for new observations."""
        if not hasattr(self, "loadings_"):
            raise RuntimeError("fit must be called before transform.")
        X_array, sd_array, observed = self._data(X, sd)
        if X_array.shape[1] != self.n_features_in_:
            raise ValueError("X has a different feature count from the fitted model.")
        design = prepare_design_matrix(
            covariates,
            n_observations=X_array.shape[0],
            fit_intercept=self.fit_intercept,
        )
        if design.shape[1] != self.coefficients_.shape[0]:
            raise ValueError("covariates do not match the fitted mean model.")
        fitted = design @ self.coefficients_ if design.shape[1] else np.zeros_like(X_array)
        means, _, _ = self._e_step(
            X_array - fitted, sd_array, self.loadings_, self.noise_variance_, observed
        )
        return means

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Return constructor parameters for estimator interoperability."""
        del deep
        return {
            "n_factors": self.n_factors,
            "max_iter": self.max_iter,
            "tolerance": self.tolerance,
            "min_noise_variance": self.min_noise_variance,
            "fit_intercept": self.fit_intercept,
            "random_state": self.random_state,
            "max_dense_bytes": self.max_dense_bytes,
            "verbose": self.verbose,
            "allow_missing": self.allow_missing,
        }
