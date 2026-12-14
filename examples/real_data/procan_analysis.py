"""Replicate-based evaluation on ProCan-DepMapSanger proteomics.

Run after ``scripts/download_procan.py``:
    uv run --extra examples python examples/real_data/procan_analysis.py

One run per cell line (r1) is the estimation data. Two runs from two other peptide
preparations (r2, r3) give the noise model and the reference covariance Cov(r2, r3).

The cell lines are split in two. The noise model for one half comes from the other, and
estimate and reference come from the half itself; reported numbers average the two
directions. With noise and reference from the same lines the noise terms cancel, and the
error no longer tests the correction.
"""

from __future__ import annotations

import os

# One BLAS thread per process; must be set before NumPy is imported.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import argparse
import json
import multiprocessing
import platform
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import procan_data as pdata
import scipy
from scipy import stats

from noisecov import (
    HeteroscedasticFactorAnalysis,
    HeteroscedasticGaussianCovariance,
    corrected_covariance,
    naive_covariance,
    relative_frobenius_error,
)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/procan"
PROCESSED = ROOT / "data/processed/procan"
RESULTS = ROOT / "results/procan"
STRATA = ("low", "mid", "high")
CONFIG = {
    "eligible_observed_fraction": 0.98,
    "proteins_per_stratum": 100,
    "seed": 0,
    "sensitivity_seeds": [1, 2],
    "bootstrap_resamples": 200,
    "bootstrap_seed": 1000,
    "factor_ranks": [2, 5, 10, 20, 30],
    "folds": 5,
    "mle": {"max_iter": 500, "tolerance": 1e-6},
    "factor": {"max_iter": 500, "tolerance": 1e-5},
    "variance_curve_bins": pdata.N_BINS,
    "gold_variance_floor": 1e-3,
}
NOISE_KEYS = ("smooth", "unsmoothed", "per_measurement", "full")


# --- data preparation -------------------------------------------------------------------
def load_matrix() -> tuple[list[str], np.ndarray]:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    cache = PROCESSED / "matrix.npz"
    if not cache.exists():
        names, proteins, values = pdata.read_matrix(
            RAW / "ProCan-DepMapSanger_protein_matrix_8498_replicates.txt"
        )
        np.savez(cache, names=np.array(names), proteins=np.array(proteins), values=values)
    with np.load(cache) as data:
        return list(data["names"]), data["values"]


def prepare(seed: int) -> dict[str, Any]:
    """Build one analysis dataset per stratum and describe what was dropped."""
    names, values = load_matrix()
    with np.load(PROCESSED / "matrix.npz") as data:
        proteins = data["proteins"]
    runs = pdata.read_runs(RAW / "ProCan-DepMapSanger_mapping_file_replicates.txt")
    rng = np.random.default_rng(seed)
    lines, triples = pdata.select_triples(runs, rng)
    row = {name: i for i, name in enumerate(names)}
    instrument = {run: inst for _, run, _, inst in runs}
    reps = np.stack([values[[row[r] for r in t]] for t in triples]).astype(np.float64)
    observed = np.isfinite(reps).all(axis=1)
    fraction = observed.mean(axis=0)
    eligible = np.flatnonzero(fraction >= CONFIG["eligible_observed_fraction"])
    level = np.nanmean(reps[:, :, eligible], axis=(0, 1))
    thirds = np.array_split(eligible[np.argsort(level, kind="stable")], 3)

    report: dict[str, Any] = {
        "cell_lines_total": len({r[0] for r in runs}),
        "cell_lines_with_three_preparations": len(lines),
        "lines_on_three_instruments": sum(len({instrument[r] for r in t}) == 3 for t in triples),
        "proteins_total": int(values.shape[1]),
        "proteins_complete_in_all_lines": int(observed.all(axis=0).sum()),
        "proteins_eligible": int(eligible.size),
        "strata": {},
    }
    datasets = {}
    for name, third in zip(STRATA, thirds, strict=True):
        chosen = np.sort(rng.choice(third, CONFIG["proteins_per_stratum"], replace=False))
        keep = observed[:, chosen].all(axis=1)
        data = reps[keep][:, :, chosen]
        halves = pdata.split_halves(int(keep.sum()), rng)
        noise = pdata.cross_fit_noise(data, reps[keep][:, :, eligible], halves)
        kept_triples = [t for t, k in zip(triples, keep, strict=True) if k]
        half = np.zeros(len(data), dtype=np.int64)
        half[halves[1]] = 1
        datasets[name] = {
            "reps": data,
            "reference": reps[keep][:, :, eligible],
            "half": half,
            **noise,
            "instruments": np.array([[instrument[r] for r in t] for t in kept_triples]),
            "proteins": proteins[chosen],
        }
        report["strata"][name] = {
            "mean_log2_intensity": float(data.mean()),
            "cell_lines": int(keep.sum()),
            "cell_lines_dropped": int((~keep).sum()),
            "proteins": int(chosen.size),
        }
    return {"datasets": datasets, "report": report}


# --- estimators and metrics -------------------------------------------------------------
def held_out_log_likelihood(X: np.ndarray, sd: np.ndarray, rank: int, seed: int) -> float:
    """Mean held-out marginal log likelihood of the factor model over folds."""
    folds = np.random.default_rng(seed).permutation(X.shape[0]) % CONFIG["folds"]
    total = 0.0
    for fold in range(CONFIG["folds"]):
        train, test = folds != fold, folds == fold
        model = HeteroscedasticFactorAnalysis(rank, **CONFIG["factor"]).fit(X[train], sd[train])
        total_cov = np.repeat(model.covariance_[None], test.sum(), axis=0)
        index = np.arange(X.shape[1])
        total_cov[:, index, index] += sd[test] ** 2
        residual = X[test] - model.coefficients_[0]
        solved = np.linalg.solve(total_cov, residual[..., None])[..., 0]
        _, log_determinant = np.linalg.slogdet(total_cov)
        total += -0.5 * float(
            np.sum(log_determinant + np.sum(residual * solved, axis=1))
            + residual.size * np.log(2 * np.pi)
        )
    return total / X.shape[0]


def estimate(
    X: np.ndarray, noise: dict[str, np.ndarray], rank: int, *, scale: float = 1.0
) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """All bootstrap-able estimators of the latent covariance, plus diagnostics."""
    sd = scale * noise["smooth"]
    out = {"naive": naive_covariance(X)}
    flags = {}
    for label, kwargs in (
        ("corrected", {"sd": sd}),
        ("corrected_unsmoothed", {"sd": scale * noise["unsmoothed"]}),
        ("corrected_per_measurement", {"sd": scale * noise["per_measurement"]}),
        ("corrected_full", {"error_cov": scale**2 * noise["full"]}),
    ):
        raw = corrected_covariance(X, **kwargs)
        flags[f"{label}_raw_indefinite"] = bool(np.linalg.eigvalsh(raw)[0] < 0)
        out[label] = corrected_covariance(X, psd="clip", **kwargs)
    mle = HeteroscedasticGaussianCovariance(**CONFIG["mle"]).fit(X, sd)
    factor = HeteroscedasticFactorAnalysis(rank, **CONFIG["factor"]).fit(X, sd)
    out["mle"], out["factor"] = mle.covariance_, factor.covariance_
    flags["mle_converged"], flags["factor_converged"] = mle.converged_, factor.converged_
    return out, flags


def correlation_on(matrix: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Off-diagonal correlations among the proteins in ``mask`` (not clipped to [-1, 1])."""
    sub = matrix[np.ix_(mask, mask)]
    scale = np.sqrt(np.clip(np.diag(sub), 1e-12, None))
    return (sub / np.outer(scale, scale))[np.triu_indices(sub.shape[0], 1)]


def metrics(matrix: np.ndarray, gold: np.ndarray) -> dict[str, float]:
    mask = np.diag(gold) > CONFIG["gold_variance_floor"]
    estimate_corr, gold_corr = correlation_on(matrix, mask), correlation_on(gold, mask)
    off = ~np.eye(gold.shape[0], dtype=bool)
    return {
        "relative_frobenius_error": relative_frobenius_error(matrix, gold),
        "relative_frobenius_offdiagonal": float(
            np.linalg.norm((matrix - gold)[off]) / np.linalg.norm(gold[off])
        ),
        "correlation_rmse": float(np.sqrt(np.mean((estimate_corr - gold_corr) ** 2))),
        "offdiagonal_spearman": float(stats.spearmanr(estimate_corr, gold_corr).statistic),
        "trace_ratio": float(np.trace(matrix) / np.trace(gold)),
    }


def halves(data: dict[str, np.ndarray]) -> list[tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Each half of the lines with the cached noise estimates from the other half."""
    rows = (data["half"] == label for label in (0, 1))
    return [(data["reps"][r], {k: data[k][r] for k in NOISE_KEYS}) for r in rows]


def average(per_half: list[dict[str, dict[str, float]]]) -> dict[str, dict[str, float]]:
    first, second = per_half
    return {n: {k: (first[n][k] + second[n][k]) / 2 for k in first[n]} for n in first}


def evaluate(
    split: list[tuple[np.ndarray, dict[str, np.ndarray]]],
    ranks: list[int],
    *,
    scale: float = 1.0,
) -> tuple[dict[str, dict[str, float]], list[dict[str, bool]]]:
    """Metrics averaged over both directions, and the flags of each direction."""
    per_half, flags = [], []
    for (reps, noise), rank in zip(split, ranks, strict=True):
        estimates, half_flags = estimate(reps[:, 0], noise, rank, scale=scale)
        gold = pdata.gold_covariance(reps[:, 1], reps[:, 2])
        per_half.append({n: metrics(m, gold) for n, m in estimates.items()})
        flags.append(half_flags)
    return average(per_half), flags


# --- diagnostics and controls ------------------------------------------------------------
def quantiles(values: np.ndarray) -> list[float]:
    return [float(q) for q in np.quantile(values, [0.05, 0.25, 0.5, 0.75, 0.95])]


def off_diagonal_summary(columns: np.ndarray) -> dict[str, Any]:
    r = np.corrcoef(columns, rowvar=False)[np.triu_indices(columns.shape[1], 1)]
    return {
        "mean": float(r.mean()),
        "median_absolute": float(np.median(np.abs(r))),
        "fraction_absolute_above_0.2": float(np.mean(np.abs(r) > 0.2)),
        "quantiles_5_25_50_75_95": quantiles(r),
    }


def diagnostics(data: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    reps = data["reps"]
    difference = reps[:, 1] - reps[:, 2]
    rng = np.random.default_rng(seed)
    permuted = np.column_stack([rng.permutation(c) for c in difference.T])
    offset = np.median(difference, axis=1, keepdims=True)
    calibration = {}
    for key in ("smooth", "unsmoothed", "per_measurement"):
        z = (difference / (np.sqrt(2) * data[key])).ravel()
        calibration[key] = {
            "mean": float(z.mean()),
            "sd": float(z.std()),
            "excess_kurtosis": float(stats.kurtosis(z)),
            "fraction_above_1.96": float(np.mean(np.abs(z) > 1.96)),
            "fraction_above_3": float(np.mean(np.abs(z) > 3)),
        }
    instruments = {}
    used = data["instruments"][:, 1:]
    for name in np.unique(used):
        second, third = used[:, 0] == name, used[:, 1] == name
        signed = np.concatenate([offset[second, 0], -offset[third, 0]])
        instruments[str(name)] = {
            "runs": int(signed.size),
            "median_run_offset": float(np.median(signed)),
            "mean_squared_difference": float(np.mean(difference[second | third] ** 2)),
        }
    level = reps.mean(axis=(0, 1))
    variance = pdata.protein_noise_variance(difference)
    r1 = reps[:, 0]
    return {
        "difference_correlation": off_diagonal_summary(difference),
        "difference_correlation_permuted_null": off_diagonal_summary(permuted),
        "difference_correlation_after_removing_run_median": off_diagonal_summary(
            difference - offset
        ),
        "variance_of_difference_explained_by_run_median": float(
            1 - np.var(difference - offset) / np.var(difference)
        ),
        "calibration": calibration,
        "instruments": instruments,
        "noise_variance_quantiles_5_25_50_75_95": quantiles(variance),
        "noise_variance_vs_intensity_spearman": float(stats.spearmanr(level, variance).statistic),
        "noise_fraction_of_r1_variance_quantiles": quantiles(variance / r1.var(axis=0, ddof=1)),
        "r1_skewness_quantiles": quantiles(stats.skew(r1, axis=0)),
        "r1_excess_kurtosis_quantiles": quantiles(stats.kurtosis(r1, axis=0)),
    }


def controls(data: dict[str, np.ndarray], ranks: list[int], seed: int) -> dict[str, Any]:
    reps, noise = data["reps"], {k: data[k] for k in NOISE_KEYS}
    rng = np.random.default_rng(seed)
    gold = pdata.gold_covariance(reps[:, 1], reps[:, 2])
    shuffled_gold = pdata.gold_covariance(reps[:, 1], reps[rng.permutation(len(reps)), 2])
    off = np.triu_indices(gold.shape[0], 1)
    rank = ranks[0]
    estimates, _ = estimate(reps[:, 0], noise, rank)
    scrambled = np.column_stack([rng.permutation(c) for c in reps[:, 0].T])
    on_scrambled, _ = estimate(scrambled, noise, rank)
    every = np.ones(gold.shape[0], dtype=bool)

    def size(matrix: np.ndarray) -> float:
        return float(np.sqrt(np.mean(correlation_on(matrix, every) ** 2)))

    return {
        "gold_offdiagonal_rms_covariance": float(np.sqrt(np.mean(gold[off] ** 2))),
        "permuted_gold_offdiagonal_rms_covariance": float(
            np.sqrt(np.mean(shuffled_gold[off] ** 2))
        ),
        "permuted_gold_offdiagonal_spearman": {
            name: float(
                stats.spearmanr(correlation_on(matrix, every), shuffled_gold[off]).statistic
            )
            for name, matrix in estimates.items()
        },
        "rms_correlation_real_r1": {n: size(m) for n, m in estimates.items()},
        "rms_correlation_scrambled_r1": {n: size(m) for n, m in on_scrambled.items()},
        "sd_scaled": {
            f"{scale:g}x": evaluate(halves(data), ranks, scale=scale)[0] for scale in (0.5, 2.0)
        },
    }


# --- bootstrap --------------------------------------------------------------------------
@cache
def cached_stratum(name: str) -> dict[str, np.ndarray]:
    with np.load(stratum_path(CONFIG["seed"], name)) as data:
        return dict(data)


def bootstrap_job(job: tuple[str, list[int], int]) -> dict[str, Any]:
    """Resample lines within each half and refit the noise model on the resample."""
    name, ranks, resample = job
    data = cached_stratum(name)
    rng = np.random.default_rng([CONFIG["bootstrap_seed"], STRATA.index(name), resample])
    index = pdata.resample_within(data["half"], rng)
    split = pdata.halves_with_noise(
        data["reps"][index], data["reference"][index], data["half"][index]
    )
    values, flags = evaluate(split, ranks)
    return {
        "stratum": name,
        "resample": resample,
        "metrics": values,
        "flags": {k: (flags[0][k] + flags[1][k]) / 2 for k in flags[0]},
    }


def summarize_bootstrap(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in STRATA:
        rows = [r for r in records if r["stratum"] == name]
        estimators = list(rows[0]["metrics"])
        paired = {}
        for estimator in estimators[1:]:
            paired[estimator] = {}
            for metric in rows[0]["metrics"][estimator]:
                diff = np.array(
                    [r["metrics"][estimator][metric] - r["metrics"]["naive"][metric] for r in rows]
                )
                paired[estimator][metric] = {
                    "median": float(np.median(diff)),
                    "low_2.5": float(np.percentile(diff, 2.5)),
                    "high_97.5": float(np.percentile(diff, 97.5)),
                }
        out[name] = {
            "resamples": len(rows),
            "paired_difference_from_naive": paired,
            "fraction": {
                k: float(np.mean([r["flags"][k] for r in rows])) for k in rows[0]["flags"]
            },
        }
    return out


# --- main -------------------------------------------------------------------------------
def environment() -> dict[str, str]:
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(terse=True),
        "git": commit,
    }


def write(name: str, payload: Any) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, allow_nan=False) + "\n"
    (RESULTS / f"{name}.json").write_text(text, encoding="utf-8")


def point_estimates(data: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    ranks, scores, per_half, flags = [], [], [], []
    seconds, excluded = 0.0, []
    for reps, noise in halves(data):
        score = {
            rank: held_out_log_likelihood(reps[:, 0], noise["smooth"], rank, seed)
            for rank in CONFIG["factor_ranks"]
        }
        rank = max(score, key=lambda k: score[k])
        start = time.perf_counter()
        estimates, half_flags = estimate(reps[:, 0], noise, rank)
        seconds += time.perf_counter() - start
        mle_full = HeteroscedasticGaussianCovariance(**CONFIG["mle"]).fit(
            reps[:, 0], error_cov=noise["full"]
        )
        estimates["mle_full"] = mle_full.covariance_
        half_flags["mle_full_converged"] = mle_full.converged_
        gold = pdata.gold_covariance(reps[:, 1], reps[:, 2])
        ranks.append(rank)
        scores.append({str(k): v for k, v in score.items()})
        per_half.append({n: metrics(m, gold) for n, m in estimates.items()})
        flags.append(half_flags)
        excluded.append(int(np.sum(np.diag(gold) <= CONFIG["gold_variance_floor"])))
    return {
        "factor_ranks": ranks,
        "held_out_log_likelihood": scores,
        "metrics": average(per_half),
        "flags": flags,
        "seconds_for_bootstrapped_estimators": seconds,
        "proteins_excluded_from_correlation": excluded,
    }


def stratum_path(seed: int, name: str) -> Path:
    return PROCESSED / f"seed{seed}_{name}.npz"


def point_job(job: tuple[int, str]) -> dict[str, Any]:
    """Point estimates for one stratum; diagnostics and controls for the primary seed."""
    seed, name = job
    with np.load(stratum_path(seed, name)) as handle:
        data = dict(handle)
    out: dict[str, Any] = {"point": point_estimates(data, seed)}
    if seed == CONFIG["seed"]:
        out["diagnostics"] = diagnostics(data, seed)
        out["controls"] = controls(data, out["point"]["factor_ranks"], seed)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resamples", type=int, default=CONFIG["bootstrap_resamples"])
    arguments = parser.parse_args()
    started = time.perf_counter()
    produced_by = environment()  # recorded before the run starts

    seeds = [CONFIG["seed"], *CONFIG["sensitivity_seeds"]]
    reports = {}
    for seed in seeds:
        prepared = prepare(seed)
        reports[seed] = prepared["report"]
        for name, data in prepared["datasets"].items():
            np.savez(stratum_path(seed, name), **data)
    print(f"prepared {time.perf_counter() - started:.0f}s", flush=True)

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=arguments.workers, mp_context=context) as pool:
        point_jobs = [(seed, name) for seed in seeds for name in STRATA]
        results = {}
        for job, result in zip(point_jobs, pool.map(point_job, point_jobs), strict=True):
            results[job] = result
            print(f"point {job} {time.perf_counter() - started:.0f}s", flush=True)
        header = {"environment": produced_by, "config": CONFIG, "data": reports[CONFIG["seed"]]}
        primary = {name: results[CONFIG["seed"], name] for name in STRATA}
        for output, key in (("summary", "point"), ("diagnostics",) * 2, ("controls",) * 2):
            write(output, header | {"strata": {n: primary[n][key] for n in STRATA}})
        write(
            "sensitivity",
            header
            | {
                "seeds": {
                    str(seed): {
                        "data": reports[seed],
                        "strata": {n: results[seed, n]["point"] for n in STRATA},
                    }
                    for seed in CONFIG["sensitivity_seeds"]
                }
            },
        )

        jobs = [
            (name, primary[name]["point"]["factor_ranks"], b)
            for b in range(arguments.resamples)
            for name in STRATA
        ]
        records = []
        for done, record in enumerate(pool.map(bootstrap_job, jobs), 1):
            records.append(record)
            if done % 30 == 0:
                elapsed = time.perf_counter() - started
                print(f"bootstrap {done}/{len(jobs)} {elapsed:.0f}s", flush=True)
    write("bootstrap", header | {"summary": summarize_bootstrap(records), "resamples": records})
    write("runtime", {"environment": produced_by, "seconds": time.perf_counter() - started})


if __name__ == "__main__":
    main()
