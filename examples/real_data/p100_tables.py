"""Write the tables in ``docs/real-data-p100.md`` from the committed P100 results.

Run with:
    uv run python examples/real_data/p100_tables.py          # rewrite the tables
    uv run python examples/real_data/p100_tables.py --check  # fail if they are stale

Only the standard library is needed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/p100"
DOCUMENT = ROOT / "docs/real-data-p100.md"
LEVELS = {"normalised": "Normalised", "raw_ratios": "Raw ratios"}
ESTIMATORS = {
    "naive": "Naive",
    "corrected": "Corrected (diagonal)",
    "corrected_full": "Corrected (full noise covariance)",
    "factor": "Factor (diagonal)",
}
METRICS = {
    "relative_frobenius_error": "Rel. Frobenius",
    "relative_frobenius_offdiagonal": "Off-diagonal only",
    "correlation_rmse": "Correlation RMSE",
    "offdiagonal_spearman": "Spearman",
    "trace_ratio": "Trace ratio",
}


def load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def per_level(header: str, levels: dict[str, Any], rows: list[tuple[str, Any, str]]) -> str:
    return table(
        [header, *LEVELS.values()],
        [[label, *[format(get(levels[k]), spec) for k in LEVELS]] for label, get, spec in rows],
    )


def data_table(levels: dict[str, Any]) -> str:
    return per_level(
        "Data",
        levels,
        [
            ("Wells", lambda v: v["data"]["wells"], "d"),
            ("Probes used (of 96)", lambda v: v["data"]["probes_used"], "d"),
            ("Conditions used", lambda v: v["data"]["conditions_used"], "d"),
            (
                "Conditions with three replicate wells",
                lambda v: v["data"]["conditions_with_three_replicates"],
                "d",
            ),
            (
                "Of these, replicates in adjacent columns of one row",
                lambda v: min(
                    v["data"]["conditions_with_replicates_in_one_row"],
                    v["data"]["conditions_with_replicates_in_one_column_block"],
                ),
                "d",
            ),
            ("Plates", lambda v: v["data"]["plates"], "d"),
            ("Cell lines", lambda v: v["data"]["cell_lines"], "d"),
        ],
    )


def noise_table(levels: dict[str, Any]) -> str:
    def diagnostic(*keys: str) -> Any:
        def get(entry: Any) -> Any:
            value = entry["diagnostics"]
            for key in keys:
                value = value[key]
            return value

        return get

    return per_level(
        "Noise diagnostic",
        levels,
        [
            (
                "Median share of a probe's variance that lies between plates",
                diagnostic("median_variance_fraction_between_plates"),
                ".0%",
            ),
            (
                "Median noise variance / within-plate variance",
                diagnostic("median_noise_fraction_of_within_plate_variance"),
                ".0%",
            ),
            (
                "Probe pairs with noise correlation above 0.2 in size",
                diagnostic("difference_correlation", "fraction_absolute_above_0.2"),
                ".0%",
            ),
            (
                "Same, after permuting wells separately per probe",
                diagnostic("difference_correlation_permuted_null", "fraction_absolute_above_0.2"),
                ".0%",
            ),
            (
                "Probes whose noise estimate is at least their within-plate variance",
                diagnostic("fraction_probes_with_noise_above_within_plate_variance"),
                ".0%",
            ),
            ("Mean noise correlation", diagnostic("difference_correlation", "mean"), ".2f"),
            ("Standardised replicate differences: sd", diagnostic("calibration", "sd"), ".2f"),
            (
                "Standardised replicate differences: excess kurtosis",
                diagnostic("calibration", "excess_kurtosis"),
                ".1f",
            ),
            (
                "Share beyond 3 (Gaussian: 0.27%)",
                diagnostic("calibration", "fraction_above_3"),
                ".1%",
            ),
        ],
    )


def metric_table(title: str, metrics: dict[str, Any]) -> str:
    return table(
        [title, *METRICS.values()],
        [
            [label, *[f"{metrics[name][m]:.3f}" for m in METRICS]]
            for name, label in ESTIMATORS.items()
        ],
    )


def point_tables(levels: dict[str, Any]) -> str:
    return "\n\n".join(
        metric_table(title, levels[key]["point"]["metrics"]) for key, title in LEVELS.items()
    )


def bootstrap_tables(levels: dict[str, Any], bootstrap: dict[str, Any]) -> str:
    shown = ("relative_frobenius_error", "correlation_rmse", "offdiagonal_spearman")
    out = []
    for key, title in LEVELS.items():
        point = levels[key]["point"]["metrics"]
        rows = []
        for name, entry in bootstrap["levels"][key]["summary"].items():
            for metric in shown:
                spread = entry[metric]
                rows.append(
                    [
                        ESTIMATORS[name],
                        METRICS[metric],
                        f"{point[name][metric] - point['naive'][metric]:+.3f}",
                        f"{spread['median']:+.3f}",
                        f"[{spread['low_2.5']:+.3f}, {spread['high_97.5']:+.3f}]",
                    ]
                )
        header = [f"{title}: minus naive", "Metric", "Point", "Bootstrap median", "95% interval"]
        out.append(table(header, rows))
    return "\n\n".join(out)


def block_tables(levels: dict[str, Any]) -> str:
    return "\n\n".join(
        metric_table(title, levels[key]["by_column_block"]) for key, title in LEVELS.items()
    )


def sensitivity_table(summary: dict[str, Any], sensitivity: dict[str, Any]) -> str:
    seeds = {str(summary["config"]["seed"]): summary["levels"]["normalised"]["point"]}
    seeds |= {seed: entry["point"] for seed, entry in sensitivity["seeds"].items()}
    header = [
        "Estimator (normalised)",
        *[f"Seed {s}: Frobenius / corr. RMSE" for s in seeds],
    ]
    rows = [
        [
            label,
            *[
                f"{p['metrics'][name]['relative_frobenius_error']:.3f} / "
                f"{p['metrics'][name]['correlation_rmse']:.3f}"
                for p in seeds.values()
            ],
        ]
        for name, label in ESTIMATORS.items()
    ]
    return table(header, rows)


def scaled_table(levels: dict[str, Any]) -> str:
    entry = levels["normalised"]
    scales = {
        "0.5x": entry["sd_scaled"]["0.5x"],
        "1x": entry["point"]["metrics"],
        "2x": entry["sd_scaled"]["2x"],
    }
    header = ["Estimator (normalised)", *[f"sd {s}: Frobenius / corr. RMSE" for s in scales]]
    rows = [
        [
            label,
            *[
                f"{m[name]['relative_frobenius_error']:.3f} / {m[name]['correlation_rmse']:.3f}"
                for m in scales.values()
            ],
        ]
        for name, label in ESTIMATORS.items()
    ]
    return table(header, rows)


def permutation_table(levels: dict[str, Any]) -> str:
    def interval(entry: Any) -> str:
        low, median, high = entry["permutations"]["permuted_offdiagonal_rms_2.5_50_97.5"]
        return f"{median:.3f} [{low:.3f}, {high:.3f}]"

    return table(
        ["Off-diagonal RMS covariance", *LEVELS.values()],
        [
            [
                "Reference",
                *[f"{levels[k]['permutations']['reference_offdiagonal_rms']:.3f}" for k in LEVELS],
            ],
            ["Permuted reference, median [2.5%, 97.5%]", *[interval(levels[k]) for k in LEVELS]],
        ],
    )


def blocks() -> dict[str, str]:
    summary = load("summary")
    levels = summary["levels"]
    return {
        "p100-data": data_table(levels),
        "p100-noise": noise_table(levels),
        "p100-point": point_tables(levels),
        "p100-bootstrap": bootstrap_tables(levels, load("bootstrap")),
        "p100-blocks": block_tables(levels),
        "p100-sensitivity": sensitivity_table(summary, load("sensitivity")),
        "p100-scaled": scaled_table(levels),
        "p100-permutations": permutation_table(levels),
    }


def render(text: str, content: dict[str, str]) -> str:
    """Replace the body of every generated block in ``text``."""
    pattern = re.compile(r"(<!-- BEGIN (\S+) -->\n).*?(<!-- END \2 -->)", re.DOTALL)
    return pattern.sub(lambda m: f"{m[1]}\n{content[m[2]]}\n\n{m[3]}", text)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    arguments = parser.parse_args()
    old = DOCUMENT.read_text(encoding="utf-8")
    new = render(old, blocks())
    if arguments.check:
        if new != old:
            raise SystemExit("stale generated tables in docs/real-data-p100.md")
    else:
        DOCUMENT.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
