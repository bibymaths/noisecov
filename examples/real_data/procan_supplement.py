"""Checks added after inspecting the primary ProCan results (not pre-specified).

Run after ``procan_analysis.py``:
    uv run --extra examples python examples/real_data/procan_supplement.py

- ``ranks``: held-out likelihood over a wider grid, on all cell lines.
- ``permutations``: the label-permutation control repeated many times.
- ``distinct_instruments``: the primary evaluation restricted to cell lines whose three
  runs come from three different instruments.
"""

# ruff: noqa: I001  (procan_analysis must be imported before NumPy)

from __future__ import annotations

import procan_analysis as analysis  # sets BLAS thread limits before NumPy loads

import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import numpy as np
import procan_data as pdata
from scipy import stats

RANK_GRID = (2, 5, 10, 20, 30, 45, 60)
PERMUTATIONS = 200


def ranks(data: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    X, sd = data["reps"][:, 0], data["smooth"]
    return {str(rank): analysis.held_out_log_likelihood(X, sd, rank, seed) for rank in RANK_GRID}


def distinct_instruments(data: dict[str, np.ndarray], rank: list[int]) -> dict[str, Any]:
    used = np.array([len(set(row)) == 3 for row in data["instruments"]])
    subset = {k: v[used] for k, v in data.items() if k != "proteins"}
    values, _ = analysis.evaluate(analysis.halves(subset), rank)
    return {"cell_lines": int(used.sum()), "metrics": values}


def permutations(data: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    reps = data["reps"]
    rng = np.random.default_rng([seed, 7])
    every = np.ones(reps.shape[2], dtype=bool)
    off = np.triu_indices(reps.shape[2], 1)
    naive = analysis.correlation_on(analysis.naive_covariance(reps[:, 0]), every)
    gold = pdata.gold_covariance(reps[:, 1], reps[:, 2])
    rms, rank_agreement = [], []
    for _ in range(PERMUTATIONS):
        shuffled = pdata.gold_covariance(reps[:, 1], reps[rng.permutation(len(reps)), 2])
        rms.append(np.sqrt(np.mean(shuffled[off] ** 2)))
        rank_agreement.append(stats.spearmanr(naive, shuffled[off]).statistic)
    return {
        "permutations": PERMUTATIONS,
        "gold_offdiagonal_rms": float(np.sqrt(np.mean(gold[off] ** 2))),
        "permuted_offdiagonal_rms_2.5_50_97.5": np.percentile(rms, [2.5, 50, 97.5]).tolist(),
        "naive_spearman_with_permuted_2.5_50_97.5": np.percentile(
            rank_agreement, [2.5, 50, 97.5]
        ).tolist(),
    }


def run_stratum(job: tuple[str, list[int]]) -> dict[str, Any]:
    name, rank = job
    seed = analysis.CONFIG["seed"]
    data = analysis.cached_stratum(name)
    return {
        "distinct_instruments": distinct_instruments(data, rank),
        "ranks": ranks(data, seed),
        "permutations": permutations(data, seed),
    }


def main() -> None:
    import json

    summary = json.loads((analysis.RESULTS / "summary.json").read_text(encoding="utf-8"))
    produced_by = analysis.environment()
    jobs = [(name, summary["strata"][name]["factor_ranks"]) for name in analysis.STRATA]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=3, mp_context=context) as pool:
        results = list(pool.map(run_stratum, jobs))
    analysis.write(
        "supplement",
        {
            "environment": produced_by,
            "strata": dict(zip(analysis.STRATA, results, strict=True)),
        },
    )


if __name__ == "__main__":
    main()
