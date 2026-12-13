"""Shared fitting, scoring and summary code for the simulation experiments."""

from __future__ import annotations

import os

# One BLAS thread per worker process; must be set before NumPy is imported.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = "1"

import json
import multiprocessing
import platform
import subprocess
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import scipy

from noisecov import (
    HeteroscedasticFactorAnalysis,
    HeteroscedasticGaussianCovariance,
    corrected_covariance,
    correlation_rmse,
    naive_covariance,
    relative_frobenius_error,
)

ROOT = Path(__file__).resolve().parents[1]
# A latent variance at or below this makes correlations meaningless.
DEGENERATE_VARIANCE = 1e-6


def score(estimate: np.ndarray, truth: np.ndarray) -> dict[str, Any]:
    """Score one covariance estimate against the known truth."""
    defined = bool(np.all(np.diag(estimate) > DEGENERATE_VARIANCE))
    return {
        "relative_frobenius_error": relative_frobenius_error(estimate, truth),
        "correlation_rmse": correlation_rmse(estimate, truth) if defined else None,
    }


def fit_all(
    X: np.ndarray,
    sd: np.ndarray,
    truth: np.ndarray,
    *,
    factor_ranks: dict[str, int],
    mle: dict[str, Any],
    factor: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """Fit every estimator to one dataset using the standard deviations in ``sd``."""
    raw = corrected_covariance(X, sd, psd="none")
    results = {
        "naive": score(naive_covariance(X), truth),
        "corrected": score(corrected_covariance(X, sd, psd="clip"), truth),
    }
    results["corrected"]["raw_indefinite"] = bool(np.linalg.eigvalsh(raw)[0] < 0)
    model = HeteroscedasticGaussianCovariance(**mle).fit(X, sd)
    results["mle"] = score(model.covariance_, truth)
    results["mle"].update(converged=model.converged_, n_iter=model.n_iter_)
    for name, rank in factor_ranks.items():
        fitted = HeteroscedasticFactorAnalysis(rank, **factor).fit(X, sd)
        results[name] = score(fitted.covariance_, truth)
        results[name].update(converged=fitted.converged_, n_iter=fitted.n_iter_)
    return results


def _spread(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    q25, median, q75 = np.percentile(array, [25, 50, 75])
    return {
        "n": int(array.size),
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else 0.0,
    }


def summarize(runs: list[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    """Summarise per-seed results for each estimator."""
    names = list(runs[0])
    # Estimators that tie (the same fit under two names) are all counted as lowest.
    best = [
        {
            n
            for n in names
            if run[n]["relative_frobenius_error"]
            <= min(run[m]["relative_frobenius_error"] for m in names) + 1e-12
        }
        for run in runs
    ]
    summary: dict[str, dict[str, Any]] = {}
    for name in names:
        rows = [run[name] for run in runs]
        entry: dict[str, Any] = {
            "relative_frobenius_error": _spread([r["relative_frobenius_error"] for r in rows]),
            "correlation_rmse": _spread(
                [r["correlation_rmse"] for r in rows if r["correlation_rmse"] is not None]
            ),
            "fraction_lowest_frobenius": sum(name in b for b in best) / len(runs),
        }
        if "converged" in rows[0]:
            entry["fraction_converged"] = float(np.mean([r["converged"] for r in rows]))
        if "raw_indefinite" in rows[0]:
            entry["fraction_raw_indefinite"] = float(np.mean([r["raw_indefinite"] for r in rows]))
        summary[name] = entry
    return summary


def parallel_map(function: Callable[[Any], Any], jobs: Iterable[Any], workers: int) -> list[Any]:
    """Map in worker processes, preserving job order.

    Workers are spawned, not forked, so each one loads BLAS after the thread
    limit above is already in its environment.
    """
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        return list(pool.map(function, jobs))


def environment() -> dict[str, str]:
    """Record what produced a result file."""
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


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, allow_nan=False) + "\n", encoding="utf-8")
