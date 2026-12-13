"""Coverage of nominal 95% intervals for the latent covariance, on simulated data.

Run with:
    uv run python benchmarks/uncertainty_coverage.py

Four interval methods: Wald intervals from the ML observed information, percentile
intervals from nonparametric and parametric bootstraps of the corrected estimator, and a
nonparametric bootstrap of ML. Coverage is the fraction of (dataset, entry) pairs whose
interval contains the true value. ML bootstrap uses fewer datasets and resamples because
of its cost.
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from _experiment import ROOT, environment, parallel_map, write_json

from noisecov import (
    HeteroscedasticGaussianCovariance,
    bootstrap_covariance,
    simulate_measurement_error,
)

N_FEATURES = 5
CONDITIONS = [{"n_cells": c, "noise_scale": s} for s in (0.7, 2.0) for c in (100, 500, 2_000)]
SETTINGS = {"datasets": 300, "resamples": 200, "ml_datasets": 100, "ml_resamples": 100}
Z_95 = 1.959963984540054


def ml_covariance(X: np.ndarray, sd: np.ndarray) -> np.ndarray:
    return HeteroscedasticGaussianCovariance().fit(X, sd).covariance_


def record(
    lower: np.ndarray, upper: np.ndarray, truth: np.ndarray, se: np.ndarray, estimate: np.ndarray
) -> dict[str, list[float]]:
    rows, cols = np.tril_indices(N_FEATURES)
    return {
        "covered": ((lower <= truth) & (truth <= upper))[rows, cols].astype(float).tolist(),
        "se": se[rows, cols].tolist(),
        "estimate": estimate[rows, cols].tolist(),
    }


def run_dataset(job: tuple[dict[str, Any], int]) -> dict[str, Any]:
    condition, seed = job
    sim = simulate_measurement_error(n_features=N_FEATURES, random_state=seed, **condition)
    out: dict[str, Any] = {}
    model = HeteroscedasticGaussianCovariance().fit(sim.X, sim.sd)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # boundary fits return NaN
        se = model.covariance_standard_errors(sim.X, sim.sd)
    if np.isfinite(se).all():
        out["ml_information"] = record(
            model.covariance_ - Z_95 * se,
            model.covariance_ + Z_95 * se,
            sim.Sigma_true,
            se,
            model.covariance_,
        )
    for label, method in (
        ("corrected_nonparametric", "nonparametric"),
        ("corrected_parametric", "parametric"),
    ):
        boot = bootstrap_covariance(
            sim.X, sim.sd, method=method, n_resamples=SETTINGS["resamples"], random_state=seed
        )
        out[label] = record(
            boot.lower, boot.upper, sim.Sigma_true, boot.standard_error, boot.estimate
        )
    if seed < SETTINGS["ml_datasets"]:
        boot = bootstrap_covariance(
            sim.X,
            sim.sd,
            estimator=ml_covariance,
            n_resamples=SETTINGS["ml_resamples"],
            random_state=seed,
        )
        out["ml_nonparametric"] = record(
            boot.lower, boot.upper, sim.Sigma_true, boot.standard_error, boot.estimate
        )
    return out


def summarize_method(rows: list[dict[str, list[float]]], attempted: int) -> dict[str, float]:
    covered = np.array([r["covered"] for r in rows])
    se = np.array([r["se"] for r in rows])
    estimate = np.array([r["estimate"] for r in rows])
    row_index, col_index = np.tril_indices(N_FEATURES)
    diagonal = row_index == col_index
    ratio = se.mean(axis=0) / estimate.std(axis=0, ddof=1)
    return {
        "datasets": len(rows),
        "fraction_with_interval": len(rows) / attempted,
        "coverage_variances": float(covered[:, diagonal].mean()),
        "coverage_covariances": float(covered[:, ~diagonal].mean()),
        "median_se_over_empirical_sd": float(np.median(ratio)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/uncertainty_coverage.json")
    arguments = parser.parse_args()
    produced_by = environment()  # recorded before the run starts
    seeds = range(SETTINGS["datasets"])
    records = []
    for condition in CONDITIONS:
        runs = parallel_map(run_dataset, [(condition, s) for s in seeds], arguments.workers)
        summary = {}
        for method in (
            "ml_information",
            "corrected_nonparametric",
            "corrected_parametric",
            "ml_nonparametric",
        ):
            attempted = SETTINGS["ml_datasets" if method == "ml_nonparametric" else "datasets"]
            summary[method] = summarize_method([r[method] for r in runs if method in r], attempted)
        records.append({"condition": condition, "summary": summary})
        print(
            condition,
            {m: round(v["coverage_variances"], 3) for m, v in summary.items()},
            flush=True,
        )
    write_json(
        arguments.output,
        {
            "environment": produced_by,
            "n_features": N_FEATURES,
            "settings": SETTINGS,
            "conditions": records,
        },
    )
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
