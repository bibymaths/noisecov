"""Poster-style PDF figures of every committed result.

Run with:
    uv run --extra examples python benchmarks/plot_results.py

Reads only the JSON files in ``results/`` and writes vector PDFs to ``results/plots``.
Figures are drawn at print size for one column of an A0-class poster.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter, ScalarFormatter

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

WIDTH, ROW = 17.5, 4.6  # inches at print size
TITLE, LABEL, TICK, LEGEND, SUBTITLE = 17, 14, 13, 11.5, 10.5
GREY, GRID = "#5a5a5a", "#e6e6e6"
STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": TICK,
    "axes.labelsize": LABEL,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.1,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 1.0,
    "xtick.labelsize": TICK,
    "ytick.labelsize": TICK,
    "xtick.major.width": 1.1,
    "ytick.major.width": 1.1,
    "legend.frameon": False,
    "legend.fontsize": LEGEND,
    "lines.linewidth": 2.2,
    "lines.markersize": 8,
    "pdf.fonttype": 42,  # embed TrueType so text stays selectable
}
# name -> (short label, colour, marker, line style); identity is never colour alone
ESTIMATORS = {
    "naive": ("naive", "#222222", "o", "-"),
    "corrected": ("corrected", "#c0392b", "s", "--"),
    "mle": ("ML", "#3181bd", "^", "-."),
    "factor": ("factor", "#14667d", "D", ":"),
    "factor_rank2": ("factor r=2", "#14667d", "D", ":"),
    "factor_rankG5": ("factor r=G/5", "#795897", "X", ":"),
    "corrected_full": ("full noise", "#e5540c", "P", "-"),
    "mle_full": ("ML full noise", "#1f4d8c", "v", "--"),
}
FROBENIUS, CORRELATION = "relative_frobenius_error", "correlation_rmse"
METRICS = {
    FROBENIUS: "Frobenius error",
    CORRELATION: "Correlation RMSE",
    "offdiagonal_spearman": "Spearman",
    "trace_ratio": "Trace ratio",
}
STRATA = ("low", "mid", "high")
LEVELS = {"normalised": "normalised", "raw_ratios": "raw ratios"}


def load(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def title(axis: plt.Axes, main: str, sub: str = "") -> None:
    axis.set_title(main, loc="left", fontsize=TITLE, fontweight="bold", pad=24 if sub else 10)
    if sub:
        axis.text(0, 1.015, sub, transform=axis.transAxes, fontsize=SUBTITLE, color=GREY)


def grid(rows: int, columns: int, height: float = ROW) -> tuple[plt.Figure, np.ndarray]:
    figure, axes = plt.subplots(
        rows, columns, figsize=(WIDTH, height * rows), squeeze=False, layout="constrained"
    )
    figure.get_layout_engine().set(wspace=0.08, hspace=0.08, w_pad=0.15, h_pad=0.15)
    return figure, axes


def legend(figure: plt.Figure, axis: plt.Axes, columns: int = 8) -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    figure.legend(
        unique.values(), unique.keys(), loc="outside upper center", ncols=columns, handlelength=2.6
    )


def look(name: str) -> dict[str, Any]:
    label, colour, marker, line = ESTIMATORS[name]
    return {"label": label, "color": colour, "marker": marker, "linestyle": line}


def series(
    axis: plt.Axes,
    x: Sequence[Any],
    values: dict[str, list[float]],
    spread: dict[str, list[tuple[float, float]]] | None = None,
) -> None:
    """One line per estimator, with an optional interquartile band."""
    for name, y in values.items():
        axis.plot(x, y, **look(name))
        if spread:
            low, high = zip(*spread[name], strict=True)
            axis.fill_between(x, low, high, color=ESTIMATORS[name][1], alpha=0.1, linewidth=0)


def intervals(
    axis: plt.Axes,
    names: list[str],
    groups: dict[str, dict[str, Any]],
    metric: str,
) -> None:
    """Bootstrap median and 95% interval of the difference from naive, grouped by dataset."""
    shades = dict(zip(groups, ("o", "s", "D"), strict=False))
    colours = dict(zip(groups, ("#1f4d8c", "#3181bd", "#8fbbdd"), strict=False))
    offsets = np.linspace(-0.22, 0.22, len(groups)) if len(groups) > 1 else [0.0]
    for offset, (group, summary) in zip(offsets, groups.items(), strict=True):
        for y, name in enumerate(names):
            entry = summary[name][metric]
            axis.plot(
                [entry["low_2.5"], entry["high_97.5"]],
                [y + offset] * 2,
                color=colours[group],
                linewidth=2.6,
            )
            axis.plot(
                entry["median"],
                y + offset,
                shades[group],
                color=colours[group],
                label=group,
                markersize=7,
            )
    axis.axvline(0, color="#222222", linewidth=1.1, linestyle="--")
    axis.set_yticks(range(len(names)), [ESTIMATORS[n][0] for n in names])
    axis.set_ylim(len(names) - 0.4, -0.6)
    axis.grid(axis="x")
    axis.grid(False, axis="y")


# --- simulations ------------------------------------------------------------------------
def simulation_headline() -> plt.Figure:
    data = load("multi_seed_metrics")
    summary = data["summary"]["demo"]
    figure, axes = grid(1, 2)
    for axis, metric in zip(axes[0], (FROBENIUS, CORRELATION), strict=True):
        for i, (name, entry) in enumerate(summary.items()):
            spread = entry[metric]
            colour, marker = ESTIMATORS[name][1:3]
            axis.plot([i, i], [spread["q25"], spread["q75"]], color=colour, linewidth=3)
            axis.plot(i, spread["median"], marker, color=colour, markersize=11)
        axis.set_xticks(range(len(summary)), [ESTIMATORS[n][0] for n in summary])
        axis.set_xlim(-0.5, len(summary) - 0.5)
        axis.set_ylim(bottom=0)
        axis.set_ylabel(METRICS[metric])
        title(axis, f"Simulation · {METRICS[metric]}", f"median, IQR · {len(data['seeds'])} seeds")
    return figure


FAMILIES = {
    "features": ("Features", "G", lambda c: c["n_features"]),
    "cells": ("Observations", "C", lambda c: c["n_cells"]),
    "heteroscedasticity": ("Noise spread", "heteroscedasticity h", lambda c: c["strength"]),
    "misspecification": ("Wrong sd", "sd factor", lambda c: c["sd_factor"]),
    "structure": ("Structure", "latent covariance", lambda c: c["covariance"]),
}


def simulation_sweep(metric: str) -> plt.Figure:
    data = load("sweep_metrics")
    figure, axes = grid(2, 3)
    for axis, (family, (name, xlabel, value)) in zip(axes.flat, FAMILIES.items(), strict=False):
        records = [r for r in data["conditions"] if r["condition"]["family"] == family]
        x = [value(r["condition"]) for r in records]
        if family == "structure":
            x = [str(v).replace("_", " ") for v in x]
        values, spread = {}, {}
        for estimator in records[0]["summary"]:
            entries = [r["summary"][estimator][metric] for r in records]
            values[estimator] = [np.nan if e is None else e["median"] for e in entries]
            spread[estimator] = [
                (np.nan, np.nan) if e is None else (e["q25"], e["q75"]) for e in entries
            ]
        if family == "structure":
            for estimator, y in values.items():
                axis.plot(x, y, **(look(estimator) | {"linestyle": "none"}))
            axis.set_xlim(-0.5, len(x) - 0.5)
        else:
            series(axis, x, values, spread)
        if family in ("features", "cells"):
            axis.set_xscale("log")
            axis.set_xticks(x, [str(v) for v in x])
            axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel(xlabel)
        axis.set_ylabel(METRICS[metric])
        axis.set_ylim(bottom=0)
        title(axis, f"{name} · {METRICS[metric]}", f"median, IQR · {len(data['seeds'])} seeds")
    axes.flat[-1].axis("off")
    legend(figure, axes.flat[0])
    return figure


def simulation_single_seed() -> plt.Figure:
    data = load("ground_truth_metrics")
    figure, axes = grid(1, 2)
    for axis, metric in zip(axes[0], (FROBENIUS, CORRELATION), strict=True):
        for i, name in enumerate(data):
            axis.bar(i, data[name][metric], color=ESTIMATORS[name][1], width=0.65)
        axis.set_xticks(range(len(data)), [ESTIMATORS[n][0] for n in data])
        axis.set_ylabel(METRICS[metric])
        title(axis, f"One dataset · {METRICS[metric]}", "seed 2026, illustration only")
    return figure


def posterior_summaries() -> plt.Figure:
    data = load("posterior_summaries")
    labels = {
        "x_naive": "x, naive",
        "x_corrected": "x, corrected",
        "x_mle": "x, ML",
        "mean_naive": "post. mean, naive",
        "mean_corrected": "post. mean, corrected",
        "mean_mle": "post. mean, ML",
        "mean_plus_variance": "mean + variance",
        "mean_plus_covariance": "mean + covariance",
    }
    # Estimator colours as elsewhere; hatched bars use posterior means as input.
    colours = [ESTIMATORS[n][1] for n in ("naive", "corrected", "mle") * 2] + ["#14667d"] * 2
    hatches = [""] * 3 + ["///"] * 5
    figure, axes = grid(1, 3, height=5.4)
    panels = (
        (FROBENIUS, "Frobenius error"),
        (CORRELATION, "Correlation RMSE"),
        ("trace_ratio", "Trace ratio"),
    )
    for axis, (metric, name) in zip(axes[0], panels, strict=True):
        values = [data["summary"][k][metric] for k in labels]
        for i, (value, colour, hatch) in enumerate(zip(values, colours, hatches, strict=True)):
            face = "white" if hatch else colour
            axis.barh(i, value, height=0.68, color=face, edgecolor=colour, hatch=hatch)
        axis.set_yticks(range(len(labels)), list(labels.values()))
        axis.invert_yaxis()
        axis.grid(axis="x")
        axis.grid(False, axis="y")
        if metric == "trace_ratio":
            axis.axvline(1, color="#222222", linestyle="--", linewidth=1.1)
        if metric != FROBENIUS:
            axis.set_yticklabels([])
        title(axis, f"Posterior means · {name}", f"median · {len(data['seeds'])} seeds")
    return figure


# --- performance and validation ---------------------------------------------------------
def scaling() -> plt.Figure:
    figure, axes = grid(1, 3)
    for axis, threads, key, name in (
        (axes[0, 0], "1", "objective", "Objective, 1 thread"),
        (axes[0, 1], "default", "objective", "Objective, default threads"),
        (axes[0, 2], "1", "fit", "10-iteration fit, 1 thread"),
    ):
        for version, colour, marker, line in (
            ("before", "#222222", "o", "-"),
            ("after", "#c0392b", "s", "--"),
        ):
            cases = load(f"benchmarks/mle_{version}_threads-{threads}")["cases"]
            y = [
                c["objective_median_seconds"] if key == "objective" else c["fit"]["seconds"]
                for c in cases
            ]
            axis.plot(
                range(len(cases)), y, color=colour, marker=marker, linestyle=line, label=version
            )
        axis.set_xticks(range(len(cases)), [f"{c['n_cells']}\n{c['n_features']}" for c in cases])
        axis.set_yscale("log")
        axis.yaxis.set_major_formatter(ScalarFormatter())
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel("observations / features")
        axis.set_ylabel("seconds")
        title(axis, f"ML · {name}", "vectorised vs loop")
    legend(figure, axes[0, 0])
    return figure


def uncertainty_coverage() -> plt.Figure:
    data = load("uncertainty_coverage")
    methods = {
        "ml_information": ("ML information", "#222222", "o", "-"),
        "corrected_nonparametric": ("nonparametric", "#c0392b", "s", "--"),
        "corrected_parametric": ("parametric", "#3181bd", "^", "-."),
        "ml_nonparametric": ("ML bootstrap", "#14667d", "D", ":"),
    }
    figure, axes = grid(1, 3)
    for axis, noise in zip(axes[0, :2], (0.7, 2.0), strict=True):
        records = [r for r in data["conditions"] if r["condition"]["noise_scale"] == noise]
        x = [r["condition"]["n_cells"] for r in records]
        for key, (label, colour, marker, line) in methods.items():
            y = [100 * r["summary"][key]["coverage_variances"] for r in records]
            axis.plot(x, y, label=label, color=colour, marker=marker, linestyle=line)
        axis.axhline(95, color=GREY, linewidth=1.1, linestyle="--")
        axis.set_ylim(85, 100)
        axis.set_ylabel("coverage of variances (%)")
        title(axis, f"Coverage · noise {noise:g}", "nominal 95% intervals")
    availability = axes[0, 2]
    for noise, colour, marker in ((0.7, "#222222", "o"), (2.0, "#c0392b", "s")):
        records = [r for r in data["conditions"] if r["condition"]["noise_scale"] == noise]
        x = [r["condition"]["n_cells"] for r in records]
        y = [100 * r["summary"]["ml_information"]["fraction_with_interval"] for r in records]
        availability.plot(x, y, color=colour, marker=marker, label=f"noise {noise:g}")
    availability.set_ylim(0, 105)
    availability.set_ylabel("datasets with an interval (%)")
    availability.legend(loc="lower right")
    title(availability, "Availability · ML information", "boundary fits give none")
    for axis in axes[0]:
        axis.set_xscale("log")
        axis.set_xticks([100, 500, 2000], ["100", "500", "2000"])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_xlabel("observations")
    legend(figure, axes[0, 0])
    return figure


def rank_selection() -> plt.Figure:
    data = load("rank_selection")
    figure, axes = grid(1, 3)
    for axis, rank in zip(axes[0], (2, 4, 6), strict=True):
        records = [r for r in data["conditions"] if r["condition"]["rank"] == rank]
        x = [r["condition"]["n_cells"] for r in records]
        # The first series is drawn larger so it stays visible where the two coincide.
        for method, label, colour, marker, line, size in (
            ("cv", "held-out likelihood", "#c0392b", "s", "-", 14),
            ("bic", "BIC", "#3181bd", "^", "--", 8),
        ):
            y = [100 * r["summary"][method]["fraction_exact"] for r in records]
            style = {"color": colour, "marker": marker, "linestyle": line, "markersize": size}
            axis.plot(x, y, label=label, **style)
        axis.set_xscale("log")
        axis.set_xticks(x, [str(v) for v in x])
        axis.xaxis.set_minor_formatter(NullFormatter())
        axis.set_ylim(70, 103)
        axis.set_xlabel("observations")
        axis.set_ylabel("true rank chosen (%)")
        title(axis, f"Rank selection · true rank {rank}", f"{data['seeds']} seeds")
    legend(figure, axes[0, 0])
    return figure


# --- real data --------------------------------------------------------------------------
PROCAN = (
    "naive",
    "corrected",
    "mle",
    "factor",
    "corrected_full",
    "mle_full",
)


def procan_errors() -> plt.Figure:
    strata = load("procan/summary")["strata"]
    figure, axes = grid(2, 2)
    for axis, (metric, name) in zip(axes.flat, METRICS.items(), strict=True):
        values = {n: [strata[s]["metrics"][n][metric] for s in STRATA] for n in PROCAN}
        series(axis, STRATA, values)
        if metric == "trace_ratio":
            axis.axhline(1, color=GREY, linewidth=1.1, linestyle="--")
        axis.set_xlabel("intensity stratum")
        axis.set_ylabel(name)
        title(axis, f"ProCan · {name}", "noise from held-out cell lines")
    legend(figure, axes.flat[0])
    return figure


def procan_differences() -> plt.Figure:
    summary = load("procan/bootstrap")["summary"]
    names = ["corrected", "mle", "factor", "corrected_full"]
    figure, axes = grid(1, 3)
    groups = {s: summary[s]["paired_difference_from_naive"] for s in STRATA}
    for axis, metric in zip(axes[0], list(METRICS)[:3], strict=True):
        intervals(axis, names, groups, metric)
        axis.set_xlabel("difference from naive")
        title(axis, f"ProCan · Δ {METRICS[metric]}", "bootstrap median, 95% interval")
    legend(figure, axes[0, 0])
    return figure


def procan_sd_scale() -> plt.Figure:
    summary = load("procan/summary")["strata"]
    controls = load("procan/controls")["strata"]
    figure, axes = grid(2, 3)
    for row, metric in enumerate((FROBENIUS, CORRELATION)):
        for axis, stratum in zip(axes[row], STRATA, strict=True):
            scaled = {
                "0.5x": controls[stratum]["sd_scaled"]["0.5x"],
                "1x": summary[stratum]["metrics"],
                "2x": controls[stratum]["sd_scaled"]["2x"],
            }
            names = ("naive", "corrected", "corrected_full")
            series(axis, list(scaled), {n: [v[n][metric] for v in scaled.values()] for n in names})
            axis.set_ylim(bottom=0)
            axis.set_xlabel("sd supplied")
            axis.set_ylabel(METRICS[metric])
            title(axis, f"{stratum.title()} · {METRICS[metric]}", "ProCan, wrong sd scale")
    legend(figure, axes[0, 0])
    return figure


def noise_panels(
    axis_pairs: np.ndarray, groups: dict[str, dict[str, Any]], xlabel: str, source: str
) -> None:
    """Quantiles of between-feature noise correlation, and excess kurtosis of errors."""
    correlation, kurtosis = axis_pairs
    for offset, key, label, colour in (
        (-0.15, "difference_correlation", "observed", "#c0392b"),
        (0.15, "difference_correlation_permuted_null", "permuted", "#222222"),
    ):
        for i, group in enumerate(groups.values()):
            low, q1, median, q3, high = group[key]["quantiles_5_25_50_75_95"]
            correlation.plot([i + offset] * 2, [low, high], color=colour, linewidth=1.6)
            correlation.plot([i + offset] * 2, [q1, q3], color=colour, linewidth=8)
            correlation.plot(i + offset, median, "o", color="white", markersize=5)
        correlation.plot([], [], color=colour, linewidth=8, label=label)
    correlation.axhline(0, color=GREY, linewidth=1.1, linestyle="--")
    correlation.set_xticks(range(len(groups)), list(groups))
    correlation.set_xlim(-0.5, len(groups) - 0.5)
    correlation.set_ylabel("noise correlation")
    correlation.set_xlabel(xlabel)
    correlation.legend(loc="upper left")
    title(correlation, "Noise · correlation", f"{source}: 5-95% and middle half")
    values = [g["calibration"] for g in groups.values()]
    values = [v.get("smooth", v) for v in values]
    kurtosis.bar(
        range(len(groups)), [v["excess_kurtosis"] for v in values], color="#3181bd", width=0.6
    )
    kurtosis.set_xticks(range(len(groups)), list(groups))
    kurtosis.set_ylabel("excess kurtosis")
    kurtosis.set_xlabel(xlabel)
    title(kurtosis, "Noise · heavy tails", f"{source}: Gaussian = 0")


def procan_noise() -> plt.Figure:
    strata = load("procan/diagnostics")["strata"]
    figure, axes = grid(1, 2)
    noise_panels(axes[0], {s: strata[s] for s in STRATA}, "intensity stratum", "ProCan")
    return figure


P100 = ("naive", "corrected", "factor", "corrected_full")


def p100_errors() -> plt.Figure:
    levels = load("p100/summary")["levels"]
    figure, axes = grid(2, 4)
    for row, (level, level_name) in enumerate(LEVELS.items()):
        for axis, (metric, name) in zip(axes[row], METRICS.items(), strict=True):
            for i, estimator in enumerate(P100):
                colour = ESTIMATORS[estimator][1]
                plate = levels[level]["point"]["metrics"][estimator][metric]
                block = levels[level]["by_column_block"][estimator][metric]
                axis.bar(i - 0.2, plate, width=0.38, color=colour)
                axis.bar(i + 0.2, block, width=0.38, color="white", edgecolor=colour, hatch="///")
            axis.set_xticks(
                range(len(P100)), [ESTIMATORS[n][0] for n in P100], rotation=30, ha="right"
            )
            if metric == "trace_ratio":
                axis.axhline(1, color=GREY, linewidth=1.1, linestyle="--")
            axis.set_ylabel(name)
            title(axis, f"P100 · {name}", level_name)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color="#777777"),
        plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor="#777777", hatch="///"),
    ]
    figure.legend(
        handles,
        ["plate means removed", "plate and column block removed"],
        loc="outside upper center",
        ncols=2,
    )
    return figure


def p100_differences() -> plt.Figure:
    levels = load("p100/bootstrap")["levels"]
    figure, axes = grid(2, 3)
    names = ["corrected", "factor", "corrected_full"]
    for row, (level, level_name) in enumerate(LEVELS.items()):
        for axis, metric in zip(axes[row], list(METRICS)[:3], strict=True):
            intervals(axis, names, {level_name: levels[level]["summary"]}, metric)
            axis.set_xlabel("difference from naive")
            title(axis, f"P100 · Δ {METRICS[metric]}", f"{level_name}: median, 95% interval")
    return figure


def p100_sd_scale() -> plt.Figure:
    levels = load("p100/summary")["levels"]
    figure, axes = grid(2, 2)
    for row, (level, level_name) in enumerate(LEVELS.items()):
        entry = levels[level]
        scaled = {
            "0.5x": entry["sd_scaled"]["0.5x"],
            "1x": entry["point"]["metrics"],
            "2x": entry["sd_scaled"]["2x"],
        }
        for axis, metric in zip(axes[row], (FROBENIUS, CORRELATION), strict=True):
            series(axis, list(scaled), {n: [v[n][metric] for v in scaled.values()] for n in P100})
            axis.set_ylim(bottom=0)
            axis.set_xlabel("sd supplied")
            axis.set_ylabel(METRICS[metric])
            title(axis, f"P100 · {METRICS[metric]}", f"{level_name}, wrong sd scale")
    legend(figure, axes[0, 0])
    return figure


def p100_noise() -> plt.Figure:
    levels = load("p100/summary")["levels"]
    figure, axes = grid(1, 2)
    groups = {name: levels[key]["diagnostics"] for key, name in LEVELS.items()}
    noise_panels(axes[0], groups, "data version", "P100")
    return figure


FIGURES = {
    "simulation_headline": simulation_headline,
    "simulation_sweep_frobenius": lambda: simulation_sweep(FROBENIUS),
    "simulation_sweep_correlation": lambda: simulation_sweep(CORRELATION),
    "simulation_single_seed": simulation_single_seed,
    "posterior_summaries_misuse": posterior_summaries,
    "scaling_ml_timings": scaling,
    "uncertainty_coverage": uncertainty_coverage,
    "rank_selection": rank_selection,
    "procan_errors": procan_errors,
    "procan_bootstrap_differences": procan_differences,
    "procan_sd_scale": procan_sd_scale,
    "procan_noise": procan_noise,
    "p100_errors": p100_errors,
    "p100_bootstrap_differences": p100_differences,
    "p100_sd_scale": p100_sd_scale,
    "p100_noise": p100_noise,
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=RESULTS / "plots")
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for name, build in FIGURES.items():
            figure = build()
            path = arguments.output / f"{name}.pdf"
            # No creation date, so unchanged results give an unchanged file.
            figure.savefig(path, metadata={"CreationDate": None})
            plt.close(figure)
            print(path)


if __name__ == "__main__":
    main()
