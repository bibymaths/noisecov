"""Scaling and robustness sweep against known ground truth.

Run with:
    uv run python benchmarks/sweep.py

Families:

- ``features``: G varies at C = 1500.
- ``cells``: C varies at G = 25.
- ``heteroscedasticity``: the spread of the error bars varies from none to strong
  while the root-mean-square error bar is held fixed.
- ``misspecification``: the estimators are given ``factor * sd``.
- ``structure``: block (low rank plus diagonal) against sparse latent covariance.

``factor_rankG5`` uses rank G / 5. For the block family this is the number of
blocks, so it is an oracle choice that favours the factor model.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
from _experiment import ROOT, environment, fit_all, parallel_map, summarize, write_json

from noisecov import simulate_measurement_error

SETTINGS = {
    "mle": {"max_iter": 1_000, "tolerance": 1e-6},
    "factor": {"max_iter": 1_000, "tolerance": 1e-5},
}
RMS_SD = 0.83


def conditions() -> list[dict[str, Any]]:
    base = {"n_cells": 1_500, "n_features": 10, "covariance": "block", "sd_factor": 1.0}
    out = [{**base, "family": "features", "n_features": g} for g in (10, 25, 50, 100)]
    out += [
        {**base, "family": "cells", "n_features": 25, "n_cells": c}
        for c in (200, 500, 1_500, 5_000)
    ]
    out += [
        {**base, "family": "heteroscedasticity", "strength": h} for h in (0.0, 0.5, 1.0, 2.0, 3.0)
    ]
    out += [{**base, "family": "misspecification", "sd_factor": f} for f in (0.5, 1.0, 2.0)]
    out += [
        {**base, "family": "structure", "n_features": 25, "covariance": s}
        for s in ("block", "sparse")
    ]
    return out


def make_data(condition: dict[str, Any], seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return measurements, true error standard deviations and the true covariance."""
    strength = condition.get("strength")
    sim = simulate_measurement_error(
        n_cells=condition["n_cells"],
        n_features=condition["n_features"],
        covariance=condition["covariance"],
        noise="gene_cell",
        noise_scale=0.9 if strength is None else 0.0,
        random_state=seed,
    )
    if strength is None:
        return sim.X, sim.sd, sim.Sigma_true
    C, G = sim.X.shape
    rng = np.random.default_rng([seed, 1])
    log_sd = strength * (
        0.5 * (rng.normal(0, 0.55, (C, 1)) + rng.normal(0, 0.55, (1, G)))
        + rng.normal(0, 0.25, (C, G))
    )
    sd = np.exp(log_sd)
    sd *= RMS_SD / np.sqrt(np.mean(sd**2))
    return sim.Z_true + rng.normal(size=(C, G)) * sd, sd, sim.Sigma_true


def run_job(job: tuple[dict[str, Any], int]) -> dict[str, Any]:
    condition, seed = job
    X, sd, truth = make_data(condition, seed)
    G = condition["n_features"]
    q10, q90 = np.percentile(sd, [10, 90])
    results = fit_all(
        X,
        condition["sd_factor"] * sd,
        truth,
        factor_ranks={"factor_rank2": 2, "factor_rankG5": math.ceil(G / 5)},
        **SETTINGS,
    )
    return {
        "sd_p90_over_p10": float(q90 / q10),
        "median_sd": float(np.median(sd)),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/sweep_metrics.json")
    arguments = parser.parse_args()
    seeds = list(range(arguments.seeds))
    produced_by = environment()  # recorded before the run starts
    grid = conditions()
    runs = parallel_map(run_job, [(c, s) for c in grid for s in seeds], arguments.workers)
    records = []
    for index, condition in enumerate(grid):
        block = runs[index * len(seeds) : (index + 1) * len(seeds)]
        records.append(
            {
                "condition": condition,
                "median_sd": float(np.median([r["median_sd"] for r in block])),
                "median_sd_p90_over_p10": float(np.median([r["sd_p90_over_p10"] for r in block])),
                "summary": summarize([r["results"] for r in block]),
                "runs": [r["results"] for r in block],
            }
        )
    write_json(
        arguments.output,
        {
            "environment": produced_by,
            "settings": SETTINGS,
            "rms_sd_heteroscedasticity": RMS_SD,
            "seeds": seeds,
            "conditions": records,
        },
    )
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
