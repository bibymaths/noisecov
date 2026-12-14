"""Loading and replicate design for the LINCS P100 phosphoproteomics example."""

from __future__ import annotations

import csv
import gzip
import io
from pathlib import Path

import numpy as np
import procan_data as procan

PREFIX = "GSE101406_Broad_LINCS_P100_"


def read_table(path: Path) -> list[dict[str, str]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_gctx(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    """Return ``(sample ids, probe ids, samples x probes)`` from a gzipped GCTX file."""
    import h5py

    with gzip.open(path) as compressed, h5py.File(io.BytesIO(compressed.read()), "r") as file:
        samples = [x.decode() for x in file["0/META/COL/id"][:]]
        probes = [x.decode() for x in file["0/META/ROW/id"][:]]
        matrix = np.asarray(file["0/DATA/0/matrix"][:], dtype=np.float64)
    if matrix.shape != (len(samples), len(probes)):
        raise ValueError(f"unexpected matrix shape {matrix.shape}")
    return samples, probes, matrix


def select_triples(
    records: list[dict[str, str]], rng: np.random.Generator
) -> tuple[list[str], list[list[str]]]:
    """Three random replicate wells for every condition that has them on one plate.

    A condition is a plate, cell line, compound and dose. The order of the wells is random:
    they serve as r1, r2 and r3. Returns the plate and the sample ids of each condition.
    """
    conditions: dict[tuple[str, str, str, str], list[str]] = {}
    for row in records:
        key = (row["det_plate"], row["cell_id"], row["pert_iname"], row["pert_dose"])
        conditions.setdefault(key, []).append(row["inst_id"])
    plates, triples = [], []
    for key in sorted(conditions):
        wells = sorted(conditions[key])
        if len(wells) >= 3:
            plates.append(key[0])
            triples.append([str(w) for w in rng.choice(wells, size=3, replace=False)])
    return plates, triples


def split_within(plate: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Assign conditions to two halves, separately on every plate."""
    half = np.zeros(plate.size, dtype=np.int64)
    for name in np.unique(plate):
        rows = rng.permutation(np.flatnonzero(plate == name))
        half[rows[: rows.size // 2]] = 1
    return half


def within_plate_cross_covariance(
    first: np.ndarray, second: np.ndarray, plate: np.ndarray
) -> np.ndarray:
    """Symmetrised cross-covariance after removing each plate's mean.

    With ``first`` equal to ``second`` this is the ordinary within-plate covariance.
    """
    a, b = first.copy(), second.copy()
    names = np.unique(plate)
    for name in names:
        rows = plate == name
        a[rows] -= a[rows].mean(axis=0)
        b[rows] -= b[rows].mean(axis=0)
    cross = a.T @ b / (plate.size - names.size)
    return (cross + cross.T) / 2


def noise_from_other_half(
    reps: np.ndarray, half: np.ndarray
) -> list[tuple[np.ndarray, np.ndarray]]:
    """For each half, ``(sd, full covariance)`` of one well, built from the other half."""
    out = []
    for label in (0, 1):
        other = half != label
        difference = reps[other, 1] - reps[other, 2]
        out.append(
            (
                np.sqrt(procan.protein_noise_variance(difference)),
                procan.full_noise_covariance(difference),
            )
        )
    return out


def column_block(well: str) -> int:
    """Which group of three plate columns a well such as ``"A4"`` sits in."""
    return (int(well[1:]) - 1) // 3


def rescale_within(X: np.ndarray, group: np.ndarray) -> np.ndarray:
    """Widen each group's deviations by ``sqrt(n / (n - 1))``.

    A resample drawn with replacement from a group of ``n`` has, on average, ``(n - 1) / n``
    of its covariance. This undoes that for bootstrap samples; group means are unchanged.
    """
    out = X.copy()
    for name in np.unique(group):
        rows = group == name
        n = int(rows.sum())
        if n > 1:
            mean = out[rows].mean(axis=0)
            out[rows] = mean + (out[rows] - mean) * np.sqrt(n / (n - 1))
    return out


def centred_for_likelihood(X: np.ndarray, plate: np.ndarray) -> np.ndarray:
    """Plate-centred data scaled so that dividing by ``n`` matches dividing by ``n - plates``.

    Likelihood fits divide by ``n``. Without this their variances are smaller than those of
    the moment estimators and the reference by the plate degrees of freedom.
    """
    out = X.copy()
    names = np.unique(plate)
    for name in names:
        rows = plate == name
        out[rows] -= out[rows].mean(axis=0)
    return out * np.sqrt(plate.size / (plate.size - names.size))
