"""Why posterior means and variances are not measurements and measurement errors.

Run with:
    uv run python benchmarks/posterior_summaries.py

Data are Gaussian with known truth: ``z ~ N(mu, Sigma)``, ``x | z ~ N(z, D)``. The
posterior of ``z`` given ``x`` is computed exactly, using the true ``mu``, ``Sigma``
and ``D``, so nothing here is due to approximate inference. Estimators are then
applied to ``x`` (the intended input) and to the posterior summaries (the misuse).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
from _experiment import ROOT, environment, parallel_map, score, write_json

from noisecov import (
    HeteroscedasticGaussianCovariance,
    corrected_covariance,
    naive_covariance,
    simulate_measurement_error,
)

DATA = {
    "n_cells": 1_500,
    "n_features": 10,
    "covariance": "block",
    "noise": "gene_cell",
    "noise_scale": 0.9,
}
MLE = {"max_iter": 500, "tolerance": 1e-6}


def exact_posterior(
    X: np.ndarray, sd: np.ndarray, mean: np.ndarray, Sigma: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Posterior means (C, G) and covariances (C, G, G) of the latent values."""
    D = np.zeros((*sd.shape, sd.shape[1]))
    D[:, np.arange(sd.shape[1]), np.arange(sd.shape[1])] = sd**2
    gain = np.linalg.solve(Sigma + D, np.broadcast_to(Sigma, D.shape)).transpose(0, 2, 1)
    means = mean + np.einsum("cij,cj->ci", gain, X - mean)
    covariances = Sigma - gain @ Sigma
    return means, (covariances + covariances.transpose(0, 2, 1)) / 2


def run_seed(seed: int) -> dict[str, Any]:
    sim = simulate_measurement_error(random_state=seed, **DATA)
    means, covariances = exact_posterior(sim.X, sim.sd, sim.mean_true, sim.Sigma_true)
    post_sd = np.sqrt(np.einsum("cii->ci", covariances))
    estimates = {
        "x_naive": naive_covariance(sim.X),
        "x_corrected": corrected_covariance(sim.X, sim.sd, psd="clip"),
        "x_mle": HeteroscedasticGaussianCovariance(**MLE).fit(sim.X, sim.sd).covariance_,
        "mean_naive": naive_covariance(means),
        "mean_corrected": corrected_covariance(means, post_sd, psd="clip"),
        "mean_mle": HeteroscedasticGaussianCovariance(**MLE).fit(means, post_sd).covariance_,
        "mean_plus_variance": naive_covariance(means) + np.diag((post_sd**2).mean(axis=0)),
        "mean_plus_covariance": naive_covariance(means) + covariances.mean(axis=0),
    }
    out = {}
    for name, estimate in estimates.items():
        out[name] = score(estimate, sim.Sigma_true)
        out[name]["trace_ratio"] = float(np.trace(estimate) / np.trace(sim.Sigma_true))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=50)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/posterior_summaries.json")
    arguments = parser.parse_args()
    seeds = list(range(arguments.seeds))
    produced_by = environment()  # recorded before the run starts
    runs = parallel_map(run_seed, seeds, arguments.workers)
    summary = {
        name: {
            metric: float(np.median([run[name][metric] for run in runs]))
            for metric in ("relative_frobenius_error", "trace_ratio")
        }
        | {
            "correlation_rmse": float(
                np.median(
                    [
                        run[name]["correlation_rmse"]
                        for run in runs
                        if run[name]["correlation_rmse"] is not None
                    ]
                )
            ),
            "n_correlation_defined": sum(run[name]["correlation_rmse"] is not None for run in runs),
        }
        for name in runs[0]
    }
    write_json(
        arguments.output,
        {
            "environment": produced_by,
            "data": DATA,
            "mle": MLE,
            "seeds": seeds,
            "summary": summary,
            "runs": runs,
        },
    )
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
