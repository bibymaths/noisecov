"""Repeat the ground-truth demonstration over many seeds.

Run with:
    uv run python benchmarks/multi_seed.py

The data and fit settings equal those of ``examples/ground_truth_demo.py``; only the
seed changes. A second set of fits with tighter tolerances measures how much the
reported errors depend on the stopping rule.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from _experiment import ROOT, environment, fit_all, parallel_map, summarize, write_json

from noisecov import simulate_measurement_error

DATA = {
    "n_cells": 1_500,
    "n_features": 10,
    "covariance": "block",
    "noise": "gene_cell",
    "noise_scale": 0.9,
}
FACTOR_RANKS = {"factor": 2}
DEMO_SETTINGS = {
    "mle": {"max_iter": 100, "tolerance": 1e-6},
    "factor": {"max_iter": 100, "tolerance": 1e-5},
}
TIGHT_SETTINGS = {
    "mle": {"max_iter": 1_000, "tolerance": 1e-10},
    "factor": {"max_iter": 1_000, "tolerance": 1e-9},
}


def run_seed(seed: int) -> dict[str, Any]:
    sim = simulate_measurement_error(random_state=seed, **DATA)
    return {
        label: fit_all(sim.X, sim.sd, sim.Sigma_true, factor_ranks=FACTOR_RANKS, **settings)
        for label, settings in (("demo", DEMO_SETTINGS), ("tight", TIGHT_SETTINGS))
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/multi_seed_metrics.json")
    arguments = parser.parse_args()
    seeds = list(range(arguments.seeds))
    produced_by = environment()  # recorded before the run starts
    runs = parallel_map(run_seed, seeds, arguments.workers)
    write_json(
        arguments.output,
        {
            "environment": produced_by,
            "data": DATA,
            "factor_ranks": FACTOR_RANKS,
            "settings": {"demo": DEMO_SETTINGS, "tight": TIGHT_SETTINGS},
            "seeds": seeds,
            "summary": {k: summarize([r[k] for r in runs]) for k in ("demo", "tight")},
            "runs": runs,
        },
    )
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
