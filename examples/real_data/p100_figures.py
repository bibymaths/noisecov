"""Figures for the LINCS P100 evaluation.

Run after ``p100_analysis.py``:
    uv run --extra examples python examples/real_data/p100_figures.py

Reads the committed JSON summaries and the downloaded data, and writes to
``docs/images/p100``.
"""

# ruff: noqa: I001  (procan_analysis, via p100_analysis, must be imported before NumPy)

from __future__ import annotations

import p100_analysis as analysis  # sets BLAS thread limits before NumPy loads

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import p100_data as pdata
import procan_data as procan
from matplotlib.ticker import FormatStrFormatter, LogLocator, NullFormatter

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
TITLES = {"normalised": "normalised", "raw_ratios": "raw ratios"}
LABELS = {
    "corrected": "corrected (diagonal)",
    "corrected_full": "corrected (full noise covariance)",
    "factor": "factor (diagonal)",
}
PANELS = (
    ("relative_frobenius_error", "relative Frobenius error"),
    ("correlation_rmse", "correlation RMSE"),
    ("offdiagonal_spearman", "off-diagonal Spearman"),
)


def style(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(colors=MUTED, labelsize=8)


def save(figure: plt.Figure, name: str) -> None:
    directory = analysis.shared.ROOT / "docs/images/p100"
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.png", dpi=160)
    plt.close(figure)


def load(name: str) -> dict:
    return json.loads((analysis.RESULTS / f"{name}.json").read_text(encoding="utf-8"))


def paired_differences() -> None:
    summary, bootstrap = load("summary"), load("bootstrap")
    figure, axes = plt.subplots(3, 2, figsize=(11, 7.5), sharey=True)
    names = list(LABELS)
    for row, (metric, title) in enumerate(PANELS):
        for column, (level, level_title) in enumerate(TITLES.items()):
            axis = axes[row, column]
            point = summary["levels"][level]["point"]["metrics"]
            values = bootstrap["levels"][level]["summary"]
            for y, name in enumerate(names):
                entry = values[name][metric]
                axis.plot([entry["low_2.5"], entry["high_97.5"]], [y, y], color=BLUE, lw=2)
                axis.plot(entry["median"], y, "o", color=BLUE, ms=6, label="bootstrap median")
                axis.plot(
                    point[name][metric] - point["naive"][metric],
                    y,
                    "D",
                    mfc="none",
                    mec=ORANGE,
                    mew=1.8,
                    ms=8,
                    label="point estimate",
                )
            axis.axvline(0, color=MUTED, lw=1)
            axis.set_yticks(range(len(names)), [LABELS[n] for n in names])
            axis.set_title(f"{level_title}: {title}", fontsize=9, color=INK)
            style(axis)
    axes[0, 0].set_ylim(len(names) - 0.6, -0.4)  # shared; first estimator on top
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles[:2], labels[:2], loc="lower center", ncols=2, frameon=False, fontsize=9)
    figure.suptitle("Difference from naive covariance (95% interval; axis scales differ)")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    save(figure, "paired_differences")


def assumption_figures() -> None:
    figure, axes = plt.subplots(3, 2, figsize=(9, 8.5))
    grid = np.linspace(-6, 6, 121)
    for column, (level, title) in enumerate(TITLES.items()):
        data, _ = analysis.prepare(level, analysis.CONFIG["seed"])
        reps, plate, half = data["reps"], data["plate"], data["half"]
        difference = reps[:, 1] - reps[:, 2]
        rng = np.random.default_rng(analysis.CONFIG["seed"])
        permuted = np.column_stack([rng.permutation(c) for c in difference.T])
        off = np.triu_indices(difference.shape[1], 1)
        noise = pdata.noise_from_other_half(reps, half)

        axis = axes[0, column]
        for values, colour, label in (
            (difference, BLUE, "observed"),
            (permuted, ORANGE, "permuted"),
        ):
            axis.hist(
                np.corrcoef(values, rowvar=False)[off],
                bins=np.linspace(-1, 1, 81),
                density=True,
                histtype="step",
                lw=1.8,
                color=colour,
                label=label,
            )
        axis.set_title(f"{title}: noise correlation between probes", fontsize=9)
        axis.legend(frameon=False, fontsize=8)

        axis = axes[1, column]
        z = np.concatenate(
            [(difference[half == k] / (np.sqrt(2) * noise[k][0])).ravel() for k in (0, 1)]
        )
        # Density over all values, including those outside the plotted range.
        counts, edges = np.histogram(z, bins=grid)
        axis.stairs(counts / (z.size * np.diff(edges)), edges, fill=True, color=BLUE)
        axis.plot(grid, np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi), color=ORANGE, lw=1.5)
        axis.set_yscale("log")
        axis.set_ylim(1e-5, 2)
        axis.set_title(f"{title}: standardised differences (line: N(0,1))", fontsize=9)

        axis = axes[2, column]
        within = np.diag(pdata.within_plate_cross_covariance(reps[:, 0], reps[:, 0], plate))
        variance = procan.protein_noise_variance(difference)
        limits = [0.8 * min(within.min(), variance.min()), 1.25 * max(within.max(), variance.max())]
        axis.plot(limits, limits, color=MUTED, lw=1)
        axis.plot(within, variance, "o", color=BLUE, ms=4)
        axis.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
        for side in (axis.xaxis, axis.yaxis):
            side.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            side.set_major_formatter(FormatStrFormatter("%g"))
            side.set_minor_formatter(NullFormatter())
        axis.set_title(f"{title}: noise variance per probe (line: all noise)", fontsize=9)
        axis.set_xlabel("within-plate variance of r1", fontsize=8)
        axis.set_ylabel("noise variance", fontsize=8)
        for axis in axes[:, column]:
            style(axis)
    figure.tight_layout()
    save(figure, "assumptions")


if __name__ == "__main__":
    paired_differences()
    assumption_figures()
