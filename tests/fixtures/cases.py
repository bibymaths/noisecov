"""Fixed-seed inputs and estimator outputs used as numerical-parity fixtures.

The committed ``parity.npz`` was produced by the estimator code as it was before the
Tier B refactors. Regenerate it only when a change in numerical output is intended:

    uv run python tests/fixtures/cases.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

import noisecov as nc

PATH = Path(__file__).with_name("parity.npz")
TIGHT = {"max_iter": 2_000, "tolerance": 1e-12}


def inputs() -> dict[str, np.ndarray]:
    """Return one small dataset with diagonal errors, full errors and covariates."""
    sim = nc.simulate_measurement_error(n_cells=120, n_features=5, random_state=11)
    rng = np.random.default_rng(12)
    covariates = rng.normal(size=(120, 2))
    X = sim.X + covariates @ rng.normal(size=(2, 5))
    factors = rng.normal(scale=0.15, size=(120, 5, 2))
    error_cov = factors @ factors.transpose(0, 2, 1)
    error_cov[:, np.arange(5), np.arange(5)] += sim.sd**2
    return {"X": X, "sd": sim.sd, "error_cov": error_cov, "covariates": covariates}


def parameters() -> np.ndarray:
    """A fixed point, away from any optimum, at which to evaluate the ML objective."""
    rng = np.random.default_rng(13)
    lower = np.tril(rng.normal(scale=0.3, size=(5, 5)), -1) + np.diag(rng.uniform(0.6, 1.4, 5))
    return nc.HeteroscedasticGaussianCovariance._pack_cholesky(lower)


def outputs() -> dict[str, np.ndarray]:
    data = inputs()
    X, sd, full, Q = (data[k] for k in ("X", "sd", "error_cov", "covariates"))
    out: dict[str, np.ndarray] = {
        "naive": nc.naive_covariance(X),
        "corrected": nc.corrected_covariance(X, sd),
        "corrected_clip": nc.corrected_covariance(X, sd, psd="clip"),
        "corrected_covariates": nc.corrected_covariance(X, sd, covariates=Q),
        "corrected_full": nc.corrected_covariance(X, error_cov=full),
    }
    variants = {
        "diag": {"sd": sd},
        "diag_covariates": {"sd": sd, "covariates": Q},
        "full": {"error_cov": full},
        "full_covariates": {"error_cov": full, "covariates": Q},
    }
    model = nc.HeteroscedasticGaussianCovariance()
    for name, kwargs in variants.items():
        design = np.column_stack([np.ones(len(X)), *([Q] if "covariates" in kwargs else [])])
        diagonal = sd**2 if "sd" in kwargs else None
        value, gradient = model._objective(
            parameters(), X, design, diagonal, None if "sd" in kwargs else full
        )
        out[f"objective_{name}"] = np.asarray(value)
        out[f"gradient_{name}"] = gradient
        fitted = nc.HeteroscedasticGaussianCovariance(**TIGHT).fit(X, **kwargs)
        out[f"mle_{name}_covariance"] = fitted.covariance_
        out[f"mle_{name}_coefficients"] = fitted.coefficients_
        out[f"mle_{name}_nll"] = np.asarray(fitted.negative_log_likelihood_)
        out[f"mle_{name}_score"] = np.asarray(fitted.score(X, **kwargs))
    factor = nc.HeteroscedasticFactorAnalysis(2, max_iter=50, tolerance=1e-10).fit(
        X, sd, covariates=Q
    )
    out["factor_covariance"] = factor.covariance_
    out["factor_coefficients"] = factor.coefficients_
    out["factor_nll"] = np.asarray(factor.negative_log_likelihood_)
    return out


if __name__ == "__main__":
    np.savez(PATH, **outputs())
    print(f"wrote {PATH}")
