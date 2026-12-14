"""Replicate-based evaluation on LINCS P100 phosphoproteomics (GEO GSE101406).

Run after ``scripts/download_lincs_p100.py``:
    uv run --extra examples python examples/real_data/p100_analysis.py

A condition is one compound, dose and cell line on one plate, with three replicate wells:
r1 is the estimation data, r2 and r3 give the reference Cov(r2, r3) and the noise model.
Conditions are split in two on every plate; the noise model for one half comes from the
other. Plate means are removed throughout, because replicates share a plate and a plate
effect would otherwise pass as signal.
"""

# ruff: noqa: I001  (procan_analysis must be imported before NumPy)

from __future__ import annotations

import procan_analysis as shared  # sets BLAS thread limits before NumPy loads

import argparse
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from typing import Any

import numpy as np
import p100_data as pdata
import procan_data as procan
from scipy import stats

from noisecov import HeteroscedasticFactorAnalysis, corrected_covariance, select_n_factors

RAW = shared.ROOT / "data/raw/lincs_p100"
RESULTS = shared.ROOT / "results/p100"
LEVELS = {
    "normalised": "Level3_QCNORM_n1684x96.gctx.gz",
    "raw_ratios": "Level2_RPT_n1713x96.gctx.gz",
}
CONFIG = {
    "probe_observed_fraction": 0.98,
    "seed": 0,
    "sensitivity_seeds": [1, 2],
    "bootstrap_resamples": 200,
    "bootstrap_seed": 2000,
    "factor_ranks": [2, 5, 10, 15, 20, 25, 30, 35],
    "permutations": 200,
    "sd_scales": [0.5, 2.0],
}


# --- data -------------------------------------------------------------------------------
@cache
def load(level: str) -> tuple[list[str], np.ndarray]:
    samples, _, matrix = pdata.read_gctx(RAW / f"{pdata.PREFIX}{LEVELS[level]}")
    return samples, matrix


def prepare(level: str, seed: int) -> tuple[dict[str, np.ndarray], dict[str, int]]:
    samples, matrix = load(level)
    present = set(samples)
    records = pdata.read_table(RAW / f"{pdata.PREFIX}inst_info.txt.gz")
    records = [r for r in records if r["inst_id"] in present]
    rng = np.random.default_rng(seed)
    plates, triples = pdata.select_triples(records, rng)
    row = {name: i for i, name in enumerate(samples)}
    reps = np.stack([matrix[[row[s] for s in triple]] for triple in triples])
    observed = np.isfinite(reps).all(axis=1)
    probes = observed.mean(axis=0) >= CONFIG["probe_observed_fraction"]
    complete = observed[:, probes].all(axis=1)
    plate = np.array(plates)[complete]
    cell = {r["inst_id"]: r["cell_id"] for r in records}
    well = {r["inst_id"]: r["det_well"] for r in records}
    blocks = [{pdata.column_block(well[s]) for s in triple} for triple in triples]
    rows_and_columns = [{well[s][0] for s in triple} for triple in triples]
    block = np.array(
        [f"{p}-{min(b)}" for p, b in zip(plates, blocks, strict=True)],
    )
    report = {
        "wells": len(records),
        "conditions_with_three_replicates": len(triples),
        "conditions_used": int(complete.sum()),
        "conditions_with_replicates_in_one_row": sum(len(r) == 1 for r in rows_and_columns),
        "conditions_with_replicates_in_one_column_block": sum(len(b) == 1 for b in blocks),
        "probes_total": int(matrix.shape[1]),
        "probes_used": int(probes.sum()),
        "plates": int(np.unique(plate).size),
        "cell_lines": len({cell[t[0]] for t, k in zip(triples, complete, strict=True) if k}),
    }
    data = {
        "reps": reps[complete][:, :, probes],
        "plate": plate,
        "half": pdata.split_within(plate, rng),
        "block": block[complete],
    }
    return data, report


def dummies(plate: np.ndarray) -> np.ndarray:
    """Plate indicators without the first plate; the estimators add the intercept."""
    return (plate[:, None] == np.unique(plate)[None, 1:]).astype(float)


# --- estimators -------------------------------------------------------------------------
def estimate(
    X: np.ndarray,
    plate: np.ndarray,
    sd: np.ndarray,
    full: np.ndarray,
    rank: int,
    *,
    scale: float = 1.0,
) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    covariates = dummies(plate)
    sd_wells = np.broadcast_to(scale * sd, X.shape)
    full_wells = np.broadcast_to(scale**2 * full, (len(X), *full.shape))
    out = {"naive": pdata.within_plate_cross_covariance(X, X, plate)}
    flags = {}
    for label, kwargs in (
        ("corrected", {"sd": sd_wells}),
        ("corrected_full", {"error_cov": full_wells}),
    ):
        raw = corrected_covariance(X, covariates=covariates, **kwargs)
        flags[f"{label}_raw_indefinite"] = bool(np.linalg.eigvalsh(raw)[0] < 0)
        out[label] = corrected_covariance(X, covariates=covariates, psd="clip", **kwargs)
    factor = HeteroscedasticFactorAnalysis(rank, **shared.CONFIG["factor"]).fit(
        pdata.centred_for_likelihood(X, plate), sd_wells
    )
    out["factor"] = factor.covariance_
    flags["factor_converged"] = factor.converged_
    return out, flags


def evaluate(
    data: dict[str, np.ndarray],
    ranks: list[int],
    *,
    scale: float = 1.0,
    noise: list[tuple[np.ndarray, np.ndarray]] | None = None,
) -> tuple[dict[str, dict[str, float]], list[dict[str, bool]]]:
    """Metrics averaged over both directions, and the flags of each direction."""
    if noise is None:
        noise = pdata.noise_from_other_half(data["reps"], data["half"])
    per_half, flags = [], []
    for label, ((sd, full), rank) in enumerate(zip(noise, ranks, strict=True)):
        rows = data["half"] == label
        reps, plate = data["reps"][rows], data["plate"][rows]
        estimates, half_flags = estimate(reps[:, 0], plate, sd, full, rank, scale=scale)
        gold = pdata.within_plate_cross_covariance(reps[:, 1], reps[:, 2], plate)
        per_half.append({n: shared.metrics(m, gold) for n, m in estimates.items()})
        flags.append(half_flags)
    return shared.average(per_half), flags


def choose_ranks(data: dict[str, np.ndarray], seed: int) -> list[int]:
    ranks = []
    noise = pdata.noise_from_other_half(data["reps"], data["half"])
    for label, (sd, _) in enumerate(noise):
        rows = data["half"] == label
        X = data["reps"][rows, 0]
        choice = select_n_factors(
            X,
            np.broadcast_to(sd, X.shape),
            CONFIG["factor_ranks"],
            covariates=dummies(data["plate"][rows]),
            random_state=seed,
            **shared.CONFIG["factor"],
        )
        ranks.append(choice.n_factors)
    return ranks


def point(data: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    ranks = choose_ranks(data, seed)
    values, flags = evaluate(data, ranks)
    return {"factor_ranks": ranks, "metrics": values, "flags": flags}


# --- diagnostics ------------------------------------------------------------------------
def diagnostics(data: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    reps, plate = data["reps"], data["plate"]
    difference = reps[:, 1] - reps[:, 2]
    rng = np.random.default_rng(seed)
    permuted = np.column_stack([rng.permutation(c) for c in difference.T])
    noise = pdata.noise_from_other_half(reps, data["half"])
    z = np.concatenate(
        [(difference[data["half"] == k] / (np.sqrt(2) * noise[k][0])).ravel() for k in (0, 1)]
    )
    within = pdata.within_plate_cross_covariance(reps[:, 0], reps[:, 0], plate)
    total = reps[:, 0].var(axis=0, ddof=1)
    variance = procan.protein_noise_variance(difference)
    exhausted = []
    for label, (sd, _) in enumerate(noise):
        rows = data["half"] == label
        half_within = pdata.within_plate_cross_covariance(reps[rows, 0], reps[rows, 0], plate[rows])
        exhausted.append(float(np.mean(sd**2 >= np.diag(half_within))))
    return {
        "fraction_probes_with_noise_above_within_plate_variance": float(np.mean(exhausted)),
        "difference_correlation": shared.off_diagonal_summary(difference),
        "difference_correlation_permuted_null": shared.off_diagonal_summary(permuted),
        "calibration": {
            "sd": float(z.std()),
            "excess_kurtosis": float(stats.kurtosis(z)),
            "fraction_above_3": float(np.mean(np.abs(z) > 3)),
        },
        "median_noise_fraction_of_within_plate_variance": float(
            np.median(variance / np.diag(within))
        ),
        "median_variance_fraction_between_plates": float(np.median(1 - np.diag(within) / total)),
    }


def permutations(data: dict[str, np.ndarray], seed: int) -> dict[str, Any]:
    """Break the pairing of r2 and r3 within plates many times."""
    reps, plate = data["reps"], data["plate"]
    off = np.triu_indices(reps.shape[2], 1)

    def rms(matrix: np.ndarray) -> float:
        return float(np.sqrt(np.mean(matrix[off] ** 2)))

    rng = np.random.default_rng([seed, 7])
    values = []
    for _ in range(CONFIG["permutations"]):
        order = np.arange(len(reps))
        for name in np.unique(plate):
            rows = np.flatnonzero(plate == name)
            order[rows] = rng.permutation(rows)
        values.append(rms(pdata.within_plate_cross_covariance(reps[:, 1], reps[order, 2], plate)))
    return {
        "reference_offdiagonal_rms": rms(
            pdata.within_plate_cross_covariance(reps[:, 1], reps[:, 2], plate)
        ),
        "permuted_offdiagonal_rms_2.5_50_97.5": np.percentile(values, [2.5, 50, 97.5]).tolist(),
    }


# --- bootstrap --------------------------------------------------------------------------
def bootstrap_job(job: tuple[dict[str, np.ndarray], list[int], int]) -> dict[str, Any]:
    data, ranks, resample = job
    rng = np.random.default_rng([CONFIG["bootstrap_seed"], resample])
    _, plate_code = np.unique(data["plate"], return_inverse=True)
    group = plate_code * 2 + data["half"]
    index = procan.resample_within(group, rng)
    sample = {k: v[index] for k, v in data.items()}
    # The noise is an uncentred second moment, so it is taken before rescaling.
    noise = pdata.noise_from_other_half(sample["reps"], sample["half"])
    sample["reps"] = np.stack(
        [pdata.rescale_within(sample["reps"][:, k], group[index]) for k in range(3)], axis=1
    )
    values, flags = evaluate(sample, ranks, noise=noise)
    return {"resample": resample, "metrics": values, "flags": flags}


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in records[0]["metrics"]:
        if name == "naive":
            continue
        out[name] = {}
        for metric in records[0]["metrics"][name]:
            difference = [
                r["metrics"][name][metric] - r["metrics"]["naive"][metric] for r in records
            ]
            low, median, high = np.percentile(difference, [2.5, 50, 97.5])
            out[name][metric] = {
                "median": float(median),
                "low_2.5": float(low),
                "high_97.5": float(high),
            }
    return out


# --- main -------------------------------------------------------------------------------
def write(name: str, payload: Any) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=1, allow_nan=False) + "\n"
    (RESULTS / f"{name}.json").write_text(text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--resamples", type=int, default=CONFIG["bootstrap_resamples"])
    arguments = parser.parse_args()
    started = time.perf_counter()
    header = {"environment": shared.environment(), "config": CONFIG}

    levels = {}
    for level in LEVELS:
        data, report = prepare(level, CONFIG["seed"])
        levels[level] = {
            "data": report,
            "point": point(data, CONFIG["seed"]),
            "diagnostics": diagnostics(data, CONFIG["seed"]),
            "permutations": permutations(data, CONFIG["seed"]),
            "sd_scaled": {},
        }
        # Stricter: remove plate-by-column-block means, since replicates are adjacent.
        by_block = data | {"plate": data["block"]}
        levels[level]["by_column_block"] = evaluate(
            by_block, levels[level]["point"]["factor_ranks"]
        )[0]
        for scale in CONFIG["sd_scales"]:
            ranks = levels[level]["point"]["factor_ranks"]
            levels[level]["sd_scaled"][f"{scale:g}x"] = evaluate(data, ranks, scale=scale)[0]
        print(f"point {level} {time.perf_counter() - started:.0f}s", flush=True)
    write("summary", header | {"levels": levels})

    sensitivity = {}
    for seed in CONFIG["sensitivity_seeds"]:
        data, report = prepare("normalised", seed)
        sensitivity[str(seed)] = {"data": report, "point": point(data, seed)}
    write("sensitivity", header | {"seeds": sensitivity})
    print(f"sensitivity {time.perf_counter() - started:.0f}s", flush=True)

    boot = {}
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=arguments.workers, mp_context=context) as pool:
        for level in LEVELS:
            data, _ = prepare(level, CONFIG["seed"])
            ranks = levels[level]["point"]["factor_ranks"]
            jobs = [(data, ranks, b) for b in range(arguments.resamples)]
            records = list(pool.map(bootstrap_job, jobs, chunksize=5))
            boot[level] = {"summary": summarize(records), "resamples": records}
            print(f"bootstrap {level} {time.perf_counter() - started:.0f}s", flush=True)
    write("bootstrap", header | {"levels": boot})


if __name__ == "__main__":
    main()
