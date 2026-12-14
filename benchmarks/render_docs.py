"""Write the generated tables in the documentation from the committed JSON.

Run with:
    uv run python benchmarks/render_docs.py          # rewrite the tables
    uv run python benchmarks/render_docs.py --check  # fail if they are stale
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = (
    "README.md",
    "docs/simulations.md",
    "docs/single-cell.md",
    "docs/scaling.md",
    "docs/uncertainty.md",
    "docs/rank-selection.md",
)
LABELS = {
    "naive": "Naive",
    "corrected": "Corrected",
    "mle": "ML",
    "factor": "Factor (rank 2)",
    "factor_rank2": "Factor (rank 2)",
    "factor_rankG5": "Factor (rank G/5)",
}
FAMILIES = {
    "features": ("Features G (C = 1500)", lambda c: str(c["n_features"])),
    "cells": ("Cells C (G = 25)", lambda c: str(c["n_cells"])),
    "heteroscedasticity": ("Strength h (G = 10, C = 1500)", lambda c: f"{c['strength']:g}"),
    "misspecification": ("sd factor (G = 10, C = 1500)", lambda c: f"{c['sd_factor']:g}x"),
    "structure": ("Latent covariance (G = 25, C = 1500)", lambda c: c["covariance"]),
}


def _interval(spread: dict[str, float] | None) -> str:
    if spread is None:
        return "undefined"
    return f"{spread['median']:.3f} [{spread['q25']:.3f}, {spread['q75']:.3f}]"


def _mean(spread: dict[str, float]) -> str:
    return f"{spread['mean']:.3f} ± {spread['sd']:.3f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def _percent(value: float | None) -> str:
    return "n/a" if value is None else f"{100 * value:.0f}%"


def headline(data: dict[str, Any]) -> str:
    header = [
        "Estimator",
        "Rel. Frobenius, median [IQR]",
        "mean ± sd",
        "Correlation RMSE, median [IQR]",
        "mean ± sd",
        "Converged",
    ]
    rows = [
        [
            LABELS[name],
            _interval(entry["relative_frobenius_error"]),
            _mean(entry["relative_frobenius_error"]),
            _interval(entry["correlation_rmse"]),
            _mean(entry["correlation_rmse"]),
            _percent(entry.get("fraction_converged")),
        ]
        for name, entry in data["summary"]["demo"].items()
    ]
    return _table(header, rows)


def tolerance(data: dict[str, Any]) -> str:
    header = ["Estimator", "Demo tolerances", "Tight tolerances", "Converged (tight)"]
    rows = []
    for name in ("mle", "factor"):
        demo, tight = (data["summary"][key][name] for key in ("demo", "tight"))
        rows.append(
            [
                LABELS[name],
                _interval(demo["relative_frobenius_error"]),
                _interval(tight["relative_frobenius_error"]),
                _percent(tight["fraction_converged"]),
            ]
        )
    return _table(header, rows)


def sweep_family(data: dict[str, Any], family: str) -> str:
    title, label = FAMILIES[family]
    records = [r for r in data["conditions"] if r["condition"]["family"] == family]
    names = list(records[0]["summary"])
    header = [title, *[LABELS[n] for n in names]]
    frobenius = [
        [
            label(r["condition"]),
            *[_interval(r["summary"][n]["relative_frobenius_error"]) for n in names],
        ]
        for r in records
    ]
    correlation = []
    for r in records:
        cells = []
        for n in names:
            spread = r["summary"][n]["correlation_rmse"]
            cell = "undefined" if spread is None else f"{spread['median']:.3f}"
            if spread is not None and spread["n"] < len(data["seeds"]):
                cell += f" (n={spread['n']})"
            cells.append(cell)
        correlation.append([label(r["condition"]), *cells])
    best = [
        [
            label(r["condition"]),
            *[_percent(r["summary"][n]["fraction_lowest_frobenius"]) for n in names],
        ]
        for r in records
    ]
    iterative = [n for n in names if "fraction_converged" in records[0]["summary"][n]]
    status = [
        [
            label(r["condition"]),
            f"{r['median_sd_p90_over_p10']:.1f}",
            f"{r['median_sd']:.2f}",
            _percent(r["summary"]["corrected"]["fraction_raw_indefinite"]),
            *[_percent(r["summary"][n]["fraction_converged"]) for n in iterative],
        ]
        for r in records
    ]
    status_header = [
        title,
        "sd p90/p10",
        "median sd",
        "Raw corrected indefinite",
        *[f"{LABELS[n]} converged" for n in iterative],
    ]
    return "\n\n".join(
        [
            "Relative Frobenius error, median [IQR]:",
            _table(header, frobenius),
            "Correlation RMSE, median (n = seeds where it is defined, if not all):",
            _table(header, correlation),
            "Share of seeds where each estimator had the lowest Frobenius error:",
            _table(header, best),
            "Diagnostics:",
            _table(status_header, status),
        ]
    )


POSTERIOR_ROWS = {
    "x_naive": "`x`, naive",
    "x_corrected": "`x`, corrected (intended use)",
    "x_mle": "`x`, ML (intended use)",
    "mean_naive": "posterior mean, naive",
    "mean_corrected": "posterior mean, corrected (**misuse**)",
    "mean_mle": "posterior mean, ML (**misuse**)",
    "mean_plus_variance": "posterior mean, naive + mean posterior variance",
    "mean_plus_covariance": "posterior mean, naive + mean posterior covariance",
}


def posterior(data: dict[str, Any]) -> str:
    header = ["Input and estimator", "Rel. Frobenius", "Correlation RMSE", "trace / true trace"]
    rows = []
    for name, label in POSTERIOR_ROWS.items():
        entry = data["summary"][name]
        rows.append(
            [
                label,
                f"{entry['relative_frobenius_error']:.3f}",
                f"{entry['correlation_rmse']:.3f}",
                f"{entry['trace_ratio']:.3f}",
            ]
        )
    return _table(header, rows)


def timings(threads: str) -> str:
    before, after = (
        json.loads((ROOT / f"results/benchmarks/mle_{v}_threads-{threads}.json").read_text("utf-8"))
        for v in ("before", "after")
    )
    header = [
        "Cells, features",
        "Objective before (s)",
        "Objective after (s)",
        "10-iteration fit before / after (s)",
        "Peak traced MiB before / after",
    ]
    rows = [
        [
            f"{b['n_cells']}, {b['n_features']}",
            f"{b['objective_median_seconds']:.4f}",
            f"{a['objective_median_seconds']:.4f}",
            f"{b['fit']['seconds']:.2f} / {a['fit']['seconds']:.2f}",
            f"{b['fit']['peak_mib']:.0f} / {a['fit']['peak_mib']:.0f}",
        ]
        for b, a in zip(before["cases"], after["cases"], strict=True)
    ]
    return _table(header, rows)


def coverage(data: dict[str, Any]) -> str:
    methods = {
        "ml_information": "ML, information",
        "corrected_nonparametric": "Corrected, nonparametric",
        "corrected_parametric": "Corrected, parametric",
        "ml_nonparametric": "ML, nonparametric",
    }
    header = [
        "Noise scale, observations",
        *methods.values(),
        "Datasets with an information interval",
    ]
    rows = []
    for record in data["conditions"]:
        condition, summary = record["condition"], record["summary"]
        cells = [
            f"{100 * summary[m]['coverage_variances']:.0f}% / "
            f"{100 * summary[m]['coverage_covariances']:.0f}%"
            for m in methods
        ]
        rows.append(
            [
                f"{condition['noise_scale']:g}, {condition['n_cells']}",
                *cells,
                _percent(summary["ml_information"]["fraction_with_interval"]),
            ]
        )
    return _table(header, rows)


def rank_selection(data: dict[str, Any]) -> str:
    header = [
        "True rank, observations",
        "Held-out likelihood: exact",
        "chosen (seeds)",
        "BIC: exact",
        "chosen (seeds)",
    ]
    rows = []
    for record in data["conditions"]:
        condition = record["condition"]
        row = [f"{condition['rank']}, {condition['n_cells']}"]
        for method in ("cv", "bic"):
            entry = record["summary"][method]
            chosen = ", ".join(f"{rank} ({n})" for rank, n in entry["counts"].items())
            row += [_percent(entry["fraction_exact"]), chosen]
        rows.append(row)
    return _table(header, rows)


def blocks() -> dict[str, str]:
    multi = json.loads((ROOT / "results/multi_seed_metrics.json").read_text(encoding="utf-8"))
    sweep = json.loads((ROOT / "results/sweep_metrics.json").read_text(encoding="utf-8"))
    summaries = json.loads((ROOT / "results/posterior_summaries.json").read_text(encoding="utf-8"))
    out = {
        "headline": headline(multi),
        "tolerance": tolerance(multi),
        "posterior": posterior(summaries),
        "timings-1": timings("1"),
        "timings-default": timings("default"),
        "coverage": coverage(
            json.loads((ROOT / "results/uncertainty_coverage.json").read_text("utf-8"))
        ),
        "rank-selection": rank_selection(
            json.loads((ROOT / "results/rank_selection.json").read_text("utf-8"))
        ),
    }
    out.update({f"sweep-{name}": sweep_family(sweep, name) for name in FAMILIES})
    return out


def render(text: str, content: dict[str, str]) -> str:
    """Replace the body of every generated block in ``text``."""
    pattern = re.compile(r"(<!-- BEGIN (\S+) -->\n).*?(<!-- END \2 -->)", re.DOTALL)
    return pattern.sub(lambda m: f"{m[1]}\n{content[m[2]]}\n\n{m[3]}", text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    content = blocks()
    stale = []
    for path in (ROOT / name for name in DOCUMENTS):
        old = path.read_text(encoding="utf-8")
        new = render(old, content)
        if new != old:
            stale.append(path.name)
            if not arguments.check:
                path.write_text(new, encoding="utf-8")
    if arguments.check and stale:
        raise SystemExit(f"stale generated tables in: {', '.join(stale)}")


if __name__ == "__main__":
    main()
