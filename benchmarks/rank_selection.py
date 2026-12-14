"""Does ``select_n_factors`` recover a known number of factors?

Run with:
    uv run python benchmarks/rank_selection.py

Data have a low-rank-plus-diagonal latent covariance with known rank and heteroscedastic
errors. Both criteria search ranks 1 to 8.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from _experiment import ROOT, environment, parallel_map, write_json

from noisecov import select_n_factors, simulate_measurement_error

N_FEATURES = 20
RANKS = list(range(1, 9))
CONDITIONS = [{"rank": r, "n_cells": c} for r in (2, 4, 6) for c in (200, 1_000, 5_000)]
NOISE_SCALE = 0.7


def run_dataset(job: tuple[dict[str, int], int]) -> dict[str, int]:
    condition, seed = job
    sim = simulate_measurement_error(
        condition["n_cells"],
        N_FEATURES,
        covariance="low_rank",
        n_factors=condition["rank"],
        noise_scale=NOISE_SCALE,
        random_state=seed,
    )
    return {
        method: select_n_factors(sim.X, sim.sd, RANKS, method=method).n_factors
        for method in ("cv", "bic")
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, default=ROOT / "results/rank_selection.json")
    arguments = parser.parse_args()
    produced_by = environment()  # recorded before the run starts
    records: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        jobs = [(condition, seed) for seed in range(arguments.seeds)]
        runs = parallel_map(run_dataset, jobs, arguments.workers)
        summary = {}
        for method in ("cv", "bic"):
            chosen = [run[method] for run in runs]
            summary[method] = {
                "fraction_exact": float(np.mean([c == condition["rank"] for c in chosen])),
                "fraction_below": float(np.mean([c < condition["rank"] for c in chosen])),
                "fraction_above": float(np.mean([c > condition["rank"] for c in chosen])),
                "counts": {str(k): v for k, v in sorted(Counter(chosen).items())},
            }
        records.append({"condition": condition, "summary": summary})
        print(condition, {m: s["fraction_exact"] for m, s in summary.items()}, flush=True)
    write_json(
        arguments.output,
        {
            "environment": produced_by,
            "n_features": N_FEATURES,
            "ranks": RANKS,
            "noise_scale": NOISE_SCALE,
            "seeds": arguments.seeds,
            "conditions": records,
        },
    )
    print(f"wrote {arguments.output}")


if __name__ == "__main__":
    main()
