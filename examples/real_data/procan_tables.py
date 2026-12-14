"""Write the tables in ``docs/real-data.md`` from the committed ProCan results.

Run with:
    uv run python examples/real_data/procan_tables.py          # rewrite the tables
    uv run python examples/real_data/procan_tables.py --check  # fail if they are stale

Only the standard library is needed.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/procan"
DOCUMENT = ROOT / "docs/real-data.md"
STRATA = ("low", "mid", "high")
ESTIMATORS = {
    "naive": "Naive",
    "corrected": "Corrected (diagonal)",
    "corrected_unsmoothed": "Corrected, unsmoothed sd",
    "corrected_per_measurement": "Corrected, per-measurement sd",
    "mle": "ML (diagonal)",
    "factor": "Factor (diagonal)",
    "corrected_full": "Corrected (full noise covariance)",
    "mle_full": "ML (full noise covariance)",
}
METRICS = {
    "relative_frobenius_error": "Relative Frobenius error",
    "correlation_rmse": "Correlation RMSE",
    "offdiagonal_spearman": "Off-diagonal Spearman",
}


def load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---", *["---:"] * (len(header) - 1)], *rows]
    return "\n".join("| " + " | ".join(row) + " |" for row in lines)


def data_table(summary: dict[str, Any]) -> str:
    rows = [
        [
            name,
            str(entry["proteins"]),
            str(entry["cell_lines"]),
            str(entry["cell_lines_dropped"]),
            f"{entry['mean_log2_intensity']:.2f}",
            " / ".join(str(r) for r in summary["strata"][name]["factor_ranks"]),
        ]
        for name, entry in summary["data"]["strata"].items()
    ]
    header = [
        "Stratum",
        "Proteins",
        "Cell lines used",
        "Cell lines dropped",
        "Mean log2 intensity",
        "Factor rank chosen (each half)",
    ]
    data = summary["data"]
    shared = (
        f"{data['lines_on_three_instruments']} of the "
        f"{data['cell_lines_with_three_preparations']} cell lines with three preparations "
        "have their three runs on three different instruments."
    )
    return table(header, rows) + "\n\n" + shared


def point_tables(summary: dict[str, Any]) -> str:
    strata = {s: summary["strata"][s]["metrics"] for s in STRATA}
    metrics = [
        "relative_frobenius_error",
        "relative_frobenius_offdiagonal",
        "correlation_rmse",
        "offdiagonal_spearman",
        "trace_ratio",
    ]
    labels = METRICS | {
        "relative_frobenius_offdiagonal": "Relative Frobenius error, off-diagonal only",
        "trace_ratio": "Trace / reference trace",
    }
    out = []
    for metric in metrics:
        rows = [
            [label, *[f"{strata[s][name][metric]:.3f}" for s in STRATA]]
            for name, label in ESTIMATORS.items()
        ]
        out.append(table([labels[metric], *STRATA], rows))
    return "\n\n".join(out)


def bootstrap_tables(bootstrap: dict[str, Any]) -> str:
    out = []
    for metric, title in METRICS.items():
        rows = []
        for name, label in ESTIMATORS.items():
            cells = []
            for stratum in STRATA:
                paired = bootstrap["summary"][stratum]["paired_difference_from_naive"]
                if name not in paired:
                    break
                entry = paired[name][metric]
                cells.append(
                    f"{entry['median']:+.3f} [{entry['low_2.5']:+.3f}, {entry['high_97.5']:+.3f}]"
                )
            if cells:
                rows.append([label, *cells])
        out.append(table([f"{title} minus naive", *STRATA], rows))
    return "\n\n".join(out)


def instrument_tables(supplement: dict[str, Any]) -> str:
    entries = {s: supplement["strata"][s]["distinct_instruments"] for s in STRATA}
    strata = {s: entries[s]["metrics"] for s in STRATA}
    names = [n for n in ESTIMATORS if n in strata["low"]]
    out = [
        table(
            ["Stratum", *STRATA],
            [["Cell lines used", *[str(entries[s]["cell_lines"]) for s in STRATA]]],
        )
    ]
    for metric, title in METRICS.items():
        rows = [[ESTIMATORS[n], *[f"{strata[s][n][metric]:.3f}" for s in STRATA]] for n in names]
        out.append(table([title, *STRATA], rows))
    return "\n\n".join(out)


def sensitivity_table(summary: dict[str, Any], sensitivity: dict[str, Any]) -> str:
    seeds = {str(summary["config"]["seed"]): summary["strata"]}
    seeds |= {seed: entry["strata"] for seed, entry in sensitivity["seeds"].items()}
    header = ["Relative Frobenius error", *[f"{s}, seed {k}" for s in STRATA for k in seeds]]
    rows = [
        [
            ESTIMATORS[name],
            *[
                f"{seeds[k][s]['metrics'][name]['relative_frobenius_error']:.3f}"
                for s in STRATA
                for k in seeds
            ],
        ]
        for name in ("naive", "corrected", "corrected_full")
    ]
    return table(header, rows)


def scaled_table(summary: dict[str, Any], controls: dict[str, Any]) -> str:
    header = ["sd used", "Estimator", *[f"{s}: Frobenius / corr. RMSE" for s in STRATA]]
    rows = []
    for scale in ("0.5x", "1x", "2x"):
        for name in ("naive", "corrected", "corrected_full"):
            cells = []
            for s in STRATA:
                source = (
                    summary["strata"][s]["metrics"]
                    if scale == "1x"
                    else controls["strata"][s]["sd_scaled"][scale]
                )
                entry = source[name]
                cells.append(
                    f"{entry['relative_frobenius_error']:.3f} / {entry['correlation_rmse']:.3f}"
                )
            rows.append([scale, ESTIMATORS[name], *cells])
    return table(header, rows)


def noise_table(diagnostics: dict[str, Any]) -> str:
    strata = diagnostics["strata"]

    def row(label: str, value: Any, spec: str) -> list[str]:
        return [label, *[format(value(strata[s]), spec) for s in STRATA]]

    rows = [
        row(
            "Share of protein pairs with noise correlation above 0.2 in size",
            lambda d: d["difference_correlation"]["fraction_absolute_above_0.2"],
            ".0%",
        ),
        row(
            "Same, after permuting cell lines separately per protein",
            lambda d: d["difference_correlation_permuted_null"]["fraction_absolute_above_0.2"],
            ".0%",
        ),
        row(
            "Median noise variance / total variance of the estimation run",
            lambda d: d["noise_fraction_of_r1_variance_quantiles"][2],
            ".0%",
        ),
        row(
            "Standardised replicate differences: sd",
            lambda d: d["calibration"]["smooth"]["sd"],
            ".2f",
        ),
        row(
            "Standardised replicate differences: excess kurtosis",
            lambda d: d["calibration"]["smooth"]["excess_kurtosis"],
            ".1f",
        ),
        row(
            "Share beyond 3 (Gaussian: 0.27%)",
            lambda d: d["calibration"]["smooth"]["fraction_above_3"],
            ".1%",
        ),
    ]
    return table(["Noise diagnostic", *STRATA], rows)


def rank_table(supplement: dict[str, Any]) -> str:
    ranks = {s: supplement["strata"][s]["ranks"] for s in STRATA}
    rows = [[rank, *[f"{ranks[s][rank]:.2f}" for s in STRATA]] for rank in ranks["low"]]
    return table(["Rank: held-out log likelihood", *STRATA], rows)


def permutation_table(supplement: dict[str, Any]) -> str:
    strata = {s: supplement["strata"][s]["permutations"] for s in STRATA}

    def interval(values: list[float]) -> str:
        return f"{values[1]:.3f} [{values[0]:.3f}, {values[2]:.3f}]"

    rows = [
        [
            "Reference, off-diagonal RMS covariance",
            *[f"{strata[s]['gold_offdiagonal_rms']:.3f}" for s in STRATA],
        ],
        [
            "Permuted reference, same",
            *[interval(strata[s]["permuted_offdiagonal_rms_2.5_50_97.5"]) for s in STRATA],
        ],
        [
            "Naive correlations against permuted reference, Spearman",
            *[interval(strata[s]["naive_spearman_with_permuted_2.5_50_97.5"]) for s in STRATA],
        ],
    ]
    return table(["Median [2.5%, 97.5%]", *STRATA], rows)


def blocks() -> dict[str, str]:
    summary, supplement = load("summary"), load("supplement")
    return {
        "procan-data": data_table(summary),
        "procan-noise": noise_table(load("diagnostics")),
        "procan-point": point_tables(summary),
        "procan-bootstrap": bootstrap_tables(load("bootstrap")),
        "procan-instruments": instrument_tables(supplement),
        "procan-sensitivity": sensitivity_table(summary, load("sensitivity")),
        "procan-scaled": scaled_table(summary, load("controls")),
        "procan-ranks": rank_table(supplement),
        "procan-permutations": permutation_table(supplement),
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
            raise SystemExit("stale generated tables in docs/real-data.md")
    else:
        DOCUMENT.write_text(new, encoding="utf-8")


if __name__ == "__main__":
    main()
