"""Figures for the ProCan evaluation.

Run after ``procan_analysis.py``:
    uv run --extra examples python examples/real_data/procan_figures.py

Reads the committed JSON summaries and the locally cached strata, and writes to
``docs/images/procan``.
"""

# ruff: noqa: I001  (procan_analysis must be imported before NumPy)

from __future__ import annotations

import procan_analysis as analysis  # sets BLAS thread limits before NumPy loads

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import procan_data as pdata

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
LABELS = {
    "corrected": "corrected (diagonal)",
    "corrected_unsmoothed": "corrected, unsmoothed sd",
    "corrected_per_measurement": "corrected, per-measurement sd",
    "corrected_full": "corrected (full noise covariance)",
    "mle": "ML (diagonal)",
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
    directory = analysis.ROOT / "docs/images/procan"
    directory.mkdir(parents=True, exist_ok=True)
    figure.savefig(directory / f"{name}.png", dpi=160)
    plt.close(figure)


def paired_differences() -> None:
    path = analysis.RESULTS / "bootstrap.json"
    summary = json.loads(path.read_text(encoding="utf-8"))["summary"]
    figure, axes = plt.subplots(3, 3, figsize=(11, 8), sharey=True, sharex="row")
    names = list(LABELS)
    for row, (metric, title) in enumerate(PANELS):
        for column, stratum in enumerate(analysis.STRATA):
            axis = axes[row, column]
            values = summary[stratum]["paired_difference_from_naive"]
            for y, name in enumerate(names):
                entry = values[name][metric]
                axis.plot([entry["low_2.5"], entry["high_97.5"]], [y, y], color=BLUE, lw=2)
                axis.plot(entry["median"], y, "o", color=BLUE, ms=6)
            axis.axvline(0, color=MUTED, lw=1)
            axis.set_yticks(range(len(names)), [LABELS[n] for n in names])
            axis.set_title(f"{stratum} intensity: {title}", fontsize=9, color=INK)
            style(axis)
    axes[0, 0].invert_yaxis()
    figure.suptitle("Difference from naive covariance (bootstrap median and 95% interval)")
    figure.tight_layout()
    save(figure, "paired_differences")


def assumption_figures() -> None:
    figure, axes = plt.subplots(3, 3, figsize=(11, 8))
    grid = np.linspace(-6, 6, 241)
    for column, stratum in enumerate(analysis.STRATA):
        data = analysis.cached_stratum(stratum)
        difference = data["reps"][:, 1] - data["reps"][:, 2]
        rng = np.random.default_rng(analysis.CONFIG["seed"])
        permuted = np.column_stack([rng.permutation(c) for c in difference.T])
        off = np.triu_indices(difference.shape[1], 1)

        axis = axes[0, column]
        for values, color, label in (
            (difference, BLUE, "observed"),
            (permuted, ORANGE, "permuted"),
        ):
            axis.hist(
                np.corrcoef(values, rowvar=False)[off],
                bins=np.linspace(-0.5, 0.8, 66),
                density=True,
                histtype="step",
                lw=1.8,
                color=color,
                label=label,
            )
        axis.set_title(f"{stratum}: noise correlation between proteins", fontsize=9)
        axis.legend(frameon=False, fontsize=8)

        axis = axes[1, column]
        z = (difference / (np.sqrt(2) * data["smooth"])).ravel()
        axis.hist(z, bins=grid, density=True, color=BLUE)
        axis.plot(grid, np.exp(-(grid**2) / 2) / np.sqrt(2 * np.pi), color=ORANGE, lw=1.5)
        axis.set_yscale("log")
        axis.set_ylim(1e-5, 1)
        axis.set_title(f"{stratum}: standardised differences (line: N(0,1))", fontsize=9)

        axis = axes[2, column]
        level = data["reps"].mean(axis=(0, 1))
        axis.plot(level, pdata.protein_noise_variance(difference), "o", color=BLUE, ms=3)
        axis.set_title(f"{stratum}: noise variance per protein", fontsize=9)
        axis.set_xlabel("mean log2 intensity", fontsize=8)
        for axis in axes[:, column]:
            style(axis)
    figure.tight_layout()
    save(figure, "assumptions")


if __name__ == "__main__":
    paired_differences()
    assumption_figures()
