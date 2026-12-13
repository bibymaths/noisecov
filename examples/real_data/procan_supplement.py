"""Checks added after inspecting the primary ProCan results (not pre-specified).

Run after ``procan_analysis.py``:
    uv run --extra examples python examples/real_data/procan_supplement.py

- ``disjoint_halves``: the noise covariance comes from one half of the cell lines and
  both the estimate and the reference from the other, so they share no replicate noise.
- ``ranks``: held-out likelihood beyond the largest rank of the primary grid.
- ``permutations``: the label-permutation control repeated many times.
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

EXTRA_RANKS = (30, 45, 60)
PERMUTATIONS = 200


def disjoint_halves(data: dict[str, np.ndarray], rank: int) -> dict[str, Any]:
    # The smoothed sd is constant within a cross-fitting half and differs between them.
    _, half = np.unique(data["smooth"], axis=0, return_inverse=True)
    if half.max() != 1:
        raise RuntimeError("expected exactly two cross-fitting halves")
    per_half = []
    for label in (0, 1):
        rows = half == label
        reps = data["reps"][rows]
        noise = {k: data[k][rows] for k in analysis.NOISE_KEYS}
        estimates, _ = analysis.estimate(reps[:, 0], noise, rank)
        estimates["mle_full"] = (
            analysis.HeteroscedasticGaussianCovariance(**analysis.CONFIG["mle"])
            .fit(reps[:, 0], error_cov=noise["full"])
            .covariance_
        )
        gold = pdata.gold_covariance(reps[:, 1], reps[:, 2])
        per_half.append({n: analysis.metrics(m, gold) for n, m in estimates.items()})
    return {
        name: {k: (per_half[0][name][k] + per_half[1][name][k]) / 2 for k in per_half[0][name]}
        for name in per_half[0]
    }


def ranks(data: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    X, sd = data["reps"][:, 0], data["smooth"]
    gold = pdata.gold_covariance(data["reps"][:, 1], data["reps"][:, 2])
    out = {}
    for rank in EXTRA_RANKS:
        model = analysis.HeteroscedasticFactorAnalysis(rank, **analysis.CONFIG["factor"]).fit(X, sd)
        out[str(rank)] = {
            "held_out_log_likelihood": analysis.held_out_log_likelihood(X, sd, rank, seed),
            "converged": model.converged_,
            "metrics": analysis.metrics(model.covariance_, gold),
        }
    return out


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


def run_stratum(job: tuple[str, int]) -> dict[str, Any]:
    name, rank = job
    seed = analysis.CONFIG["seed"]
    data = analysis.cached_stratum(name)
    return {
        "disjoint_halves": disjoint_halves(data, rank),
        "ranks": ranks(data, seed),
        "permutations": permutations(data, seed),
    }


def main() -> None:
    import json

    summary = json.loads((analysis.RESULTS / "summary.json").read_text(encoding="utf-8"))
    produced_by = analysis.environment()
    jobs = [(name, summary["strata"][name]["factor_rank"]) for name in analysis.STRATA]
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
