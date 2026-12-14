"""Loading, replicate selection and noise model for the ProCan-DepMapSanger example."""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np

# Three filename conventions occur; the group(s) identify the peptide preparation.
_PATTERNS = (
    r"^\d+_e\d+_(p\d+)_ ?([^_ ]+)_(\d+) ?_s_m\d+",
    r"^\d+_b[^_]+-t\d+-[^_]+_([^_]+)_[^_]+_m\d+_s_\d+",
    r"^\d+_[^_]+_([^_]+)_[^_]+_m\d+_s_\d+",
)
N_BINS = 20


def preparation_id(run_name: str) -> str:
    """Return the peptide-preparation identifier encoded in a run name."""
    for pattern in _PATTERNS:
        match = re.match(pattern, run_name)
        if match:
            return "-".join(match.groups())
    raise ValueError(f"unrecognised run name: {run_name}")


def read_runs(mapping_path: Path) -> list[tuple[str, str, str, str]]:
    """Return ``(cell_line, run, preparation, instrument)`` for non-control runs."""
    with mapping_path.open(newline="", encoding="utf-8") as handle:
        return [
            (
                row["Cell_line"],
                row["Automatic_MS_filename"],
                preparation_id(row["Automatic_MS_filename"]),
                row["Instrument"],
            )
            for row in csv.DictReader(handle, delimiter="\t")
            if not row["Cell_line"].startswith("Control")
        ]


def read_matrix(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Read the runs-by-proteins table; empty fields become NaN."""
    names: list[str] = []
    rows: list[np.ndarray] = []
    with path.open(encoding="utf-8") as handle:
        proteins = handle.readline().rstrip("\n").split("\t")[1:]
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            names.append(fields[0])
            rows.append(np.array([v or "nan" for v in fields[1:]], dtype=np.float32))
    return names, proteins, np.vstack(rows)


def select_triples(
    runs: list[tuple[str, str, str, str]], rng: np.random.Generator
) -> tuple[list[str], list[list[str]]]:
    """For each line with three or more preparations pick one injection from three.

    The order of the three runs is random: they serve as r1, r2 and r3. Injections
    on three different instruments are preferred when the design allows it.
    """
    by_line: dict[str, dict[str, list[tuple[str, str]]]] = {}
    for line, run, prep, instrument in runs:
        by_line.setdefault(line, {}).setdefault(prep, []).append((run, instrument))
    lines, triples = [], []
    for line in sorted(by_line):
        preps = sorted(by_line[line])
        if len(preps) < 3:
            continue
        chosen = rng.choice(preps, size=3, replace=False)
        for _ in range(50):
            picks = [by_line[line][p][rng.integers(len(by_line[line][p]))] for p in chosen]
            if len({instrument for _, instrument in picks}) == 3:
                break
        lines.append(line)
        triples.append([run for run, _ in picks])
    return lines, triples


def gold_covariance(second: np.ndarray, third: np.ndarray) -> np.ndarray:
    """Symmetrised cross-covariance of two replicates."""
    a = second - second.mean(axis=0)
    b = third - third.mean(axis=0)
    cross = a.T @ b / (a.shape[0] - 1)
    return (cross + cross.T) / 2


def protein_noise_variance(difference: np.ndarray) -> np.ndarray:
    """Noise variance of one run from replicate differences, per protein."""
    return np.mean(difference**2, axis=0) / 2


def full_noise_covariance(difference: np.ndarray) -> np.ndarray:
    """Pooled noise covariance of one run across proteins."""
    return difference.T @ difference / (2 * difference.shape[0])


def variance_curve(intensity: np.ndarray, variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean noise variance in quantile bins of mean intensity across proteins."""
    order = np.argsort(intensity)
    bins = np.array_split(order, min(N_BINS, order.size))
    return (
        np.array([intensity[b].mean() for b in bins]),
        np.array([variance[b].mean() for b in bins]),
    )


def split_halves(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    order = rng.permutation(n)
    return np.sort(order[: n // 2]), np.sort(order[n // 2 :])


def cross_fit_noise(
    reps: np.ndarray, reference: np.ndarray, halves: tuple[np.ndarray, np.ndarray]
) -> dict[str, np.ndarray]:
    """Noise estimates for each line, built only from the other half of the lines.

    Parameters
    ----------
    reps
        ``(lines, 3, proteins)`` for the proteins being analysed.
    reference
        ``(lines, 3, proteins)`` for all proteins used to fit the intensity curve.
        It may contain NaN.

    Returns
    -------
    dict
        ``smooth``, ``unsmoothed`` and ``per_measurement`` standard deviations with
        shape ``(lines, proteins)``, and ``full`` covariances with shape
        ``(lines, proteins, proteins)``.
    """
    C, _, G = reps.shape
    out = {k: np.empty((C, G)) for k in ("smooth", "unsmoothed", "per_measurement")}
    out["full"] = np.empty((C, G, G))
    for apply_to, train in (halves, halves[::-1]):
        difference = reps[train, 1] - reps[train, 2]
        level = (reps[train, 1] + reps[train, 2]).mean(axis=0) / 2
        ref_d2 = (reference[train, 1] - reference[train, 2]) ** 2 / 2
        ref_level = (reference[train, 1] + reference[train, 2]) / 2
        seen = np.isfinite(ref_d2).any(axis=0)
        x, y = variance_curve(
            np.nanmean(ref_level[:, seen], axis=0), np.nanmean(ref_d2[:, seen], axis=0)
        )
        out["smooth"][apply_to] = np.sqrt(np.interp(level, x, y))
        out["unsmoothed"][apply_to] = np.sqrt(protein_noise_variance(difference))
        out["per_measurement"][apply_to] = np.sqrt(np.interp(reps[apply_to, 0], x, y))
        out["full"][apply_to] = full_noise_covariance(difference)
    return out


def halves_with_noise(
    reps: np.ndarray, reference: np.ndarray, half: np.ndarray
) -> list[tuple[np.ndarray, dict[str, np.ndarray]]]:
    """Split into the two halves, each with the noise estimates built from the other.

    Evaluating one half at a time keeps the lines that define the noise model out of
    both the estimate and the reference. Averaging the two halves' noise over all lines
    instead would subtract almost exactly the noise already removed from the reference.
    """
    rows = (np.flatnonzero(half == 0), np.flatnonzero(half == 1))
    noise = cross_fit_noise(reps, reference, rows)
    return [(reps[r], {k: v[r] for k, v in noise.items()}) for r in rows]


def resample_within(half: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap line indices, drawn separately inside each half."""
    index = np.arange(half.size)
    for label in np.unique(half):
        rows = np.flatnonzero(half == label)
        index[rows] = rng.choice(rows, rows.size)
    return index
