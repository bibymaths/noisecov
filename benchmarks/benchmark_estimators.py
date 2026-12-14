"""Reproducible runtime and peak-Python-memory benchmarks.

Run a quick suite with:
    uv run python benchmarks/benchmark_estimators.py --quick

The full predefined dimensions are intentionally opt-in. Time the dense ML objective with:
    uv run python benchmarks/benchmark_estimators.py --mle --output mle.json

``--mle`` records the commit of the ``noisecov`` source that was actually imported, so the
same script can time another checkout by putting its ``src`` directory on ``PYTHONPATH``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import scipy

import noisecov
from noisecov import (
    HeteroscedasticFactorAnalysis,
    HeteroscedasticGaussianCovariance,
    corrected_covariance,
    naive_covariance,
    simulate_measurement_error,
)
from noisecov.psd import repair_covariance

MLE_CASES = [(300, 15), (1_500, 10), (1_500, 25), (1_500, 50), (1_500, 100)]
REPEATS = 5


def measure(function: Callable[[], Any]) -> dict[str, float]:
    """Measure wall time and, in a separate call, peak Python-tracked allocation.

    Tracing slows down code that makes many small allocations, so the timed call is
    not traced.
    """
    start = time.perf_counter()
    function()
    elapsed = time.perf_counter() - start
    tracemalloc.start()
    function()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"seconds": elapsed, "peak_mib": peak / 1024**2}


def run_mle_case(n_cells: int, n_features: int) -> dict[str, Any]:
    """Time one objective-and-gradient evaluation and a fit capped at 10 iterations."""
    sim = simulate_measurement_error(
        n_cells=n_cells,
        n_features=n_features,
        covariance="low_rank",
        n_factors=min(5, n_features - 1),
        random_state=42,
    )
    model = HeteroscedasticGaussianCovariance(max_iter=10)
    start = corrected_covariance(sim.X, sim.sd, psd="clip", min_eigenvalue=1e-6)
    parameters = model._pack_cholesky(np.linalg.cholesky(start + 1e-8 * np.eye(n_features)))
    arguments = (sim.X, np.ones((n_cells, 1)), sim.sd**2, None)
    times = []
    for _ in range(REPEATS):
        begin = time.perf_counter()
        value, _gradient = model._objective(parameters, *arguments)
        times.append(time.perf_counter() - begin)
    fitted: list[HeteroscedasticGaussianCovariance] = []
    fit = measure(lambda: fitted.append(model.fit(sim.X, sim.sd)))
    return {
        "n_cells": n_cells,
        "n_features": n_features,
        "objective_seconds": times,
        "objective_median_seconds": float(np.median(times)),
        "objective_value": value,
        "fit": fit | {"n_iter": fitted[0].n_iter_, "nll": fitted[0].negative_log_likelihood_},
    }


def environment() -> dict[str, Any]:
    """Record the imported source commit, library versions and BLAS thread setting."""
    source = Path(noisecov.__file__).resolve().parent
    commit = subprocess.run(
        ["git", "describe", "--always", "--dirty"],
        cwd=source,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    cpu = ""
    if Path("/proc/cpuinfo").exists():
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        cpu = next((x.split(":", 1)[1].strip() for x in lines if x.startswith("model name")), "")
    return {
        "noisecov_source_commit": commit,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cpu": cpu,
        "logical_cpus": os.cpu_count(),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "unset"),
    }


def run_case(n_cells: int, n_features: int) -> dict[str, Any]:
    """Run feasible estimators for one dimension pair."""
    sim = simulate_measurement_error(
        n_cells=n_cells,
        n_features=n_features,
        covariance="low_rank",
        n_factors=min(5, n_features - 1),
        random_state=42,
    )
    result: dict[str, Any] = {"n_cells": n_cells, "n_features": n_features}
    result["naive"] = measure(lambda: naive_covariance(sim.X))
    result["corrected"] = measure(lambda: corrected_covariance(sim.X, sim.sd))
    raw = corrected_covariance(sim.X, sim.sd)
    result["psd_clip"] = measure(lambda: repair_covariance(raw, method="clip"))
    rank = min(5, n_features - 1)
    result["factor_5_iterations"] = measure(
        lambda: HeteroscedasticFactorAnalysis(rank, max_iter=5).fit(sim.X, sim.sd)
    )
    if n_features <= 30 and n_cells <= 2_000:
        result["mle_10_iterations"] = measure(
            lambda: HeteroscedasticGaussianCovariance(max_iter=10).fit(sim.X, sim.sd)
        )
    else:
        result["mle"] = "skipped: dense O(C G^3) case is not representative"
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--mle", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("benchmark-results.json"))
    arguments = parser.parse_args()
    results: Any
    if arguments.mle:
        results = {"environment": environment(), "cases": [run_mle_case(*c) for c in MLE_CASES]}
    else:
        cases = [(300, 15)] if arguments.quick else [(1_000, 50), (5_000, 100), (10_000, 500)]
        results = [run_case(*case) for case in cases]
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    arguments.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
