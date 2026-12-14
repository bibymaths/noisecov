"""Invariants of the replicate-based real-data pipeline, checked on synthetic input."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/real_data"))
import procan_data as pdata


@pytest.mark.parametrize(
    ("name", "prep"),
    [
        ("180907_e0022_p02_8078_2_s_m06_1", "p02-8078-2"),
        ("180907_e0022_p02_ 8078_2 _s_m06_1", "p02-8078-2"),
        ("191006_b45-t1-13_00dmb_00jd7_m01_s_1", "00dmb"),
        ("190204_8871_004tz_008rv_m04_s_1", "004tz"),
    ],
)
def test_preparation_id(name, prep):
    assert pdata.preparation_id(name) == prep


def test_unknown_run_name_is_an_error():
    with pytest.raises(ValueError, match="unrecognised"):
        pdata.preparation_id("something_else")


def test_triples_use_three_preparations_and_distinct_instruments_when_possible():
    runs = [
        ("line", f"run{p}{i}", f"prep{p}", instrument)
        for p, instruments in enumerate((("A", "B"), ("A", "C"), ("B", "C")))
        for i, instrument in enumerate(instruments)
    ]
    runs += [("short", "x", "p0", "A"), ("short", "y", "p1", "B")]
    lines, triples = pdata.select_triples(runs, np.random.default_rng(0))
    assert lines == ["line"]
    chosen = [next(r for r in runs if r[1] == name) for name in triples[0]]
    assert len({r[2] for r in chosen}) == 3
    assert len({r[3] for r in chosen}) == 3


def _replicates(C=40_000, G=4):
    rng = np.random.default_rng(1)
    latent = rng.multivariate_normal(np.zeros(G), 0.5 + 0.5 * np.eye(G), size=C)
    noise_sd = np.array([0.3, 0.5, 0.7, 0.9])
    reps = latent[:, None, :] + rng.normal(size=(C, 3, G)) * noise_sd
    return reps, noise_sd, 0.5 + 0.5 * np.eye(G)


def test_noise_variance_and_gold_standard_recover_truth():
    reps, noise_sd, Sigma = _replicates()
    d = reps[:, 1] - reps[:, 2]
    assert np.allclose(pdata.protein_noise_variance(d), noise_sd**2, rtol=0.03)
    assert np.allclose(pdata.gold_covariance(reps[:, 1], reps[:, 2]), Sigma, atol=0.03)
    assert np.allclose(pdata.full_noise_covariance(d), np.diag(noise_sd**2), atol=0.02)


def test_cross_fit_never_uses_a_line_s_own_replicates():
    reps, _, _ = _replicates(C=400)
    halves = pdata.split_halves(400, np.random.default_rng(0))
    before = pdata.cross_fit_noise(reps, reps, halves)
    changed = reps.copy()
    changed[halves[0], 1] += 100 * np.random.default_rng(2).normal(size=(200, 4))
    after = pdata.cross_fit_noise(changed, changed, halves)
    for key in ("smooth", "unsmoothed", "full"):
        assert np.array_equal(before[key][halves[0]], after[key][halves[0]]), key


def _split_example():
    rng = np.random.default_rng(3)
    reps = rng.standard_normal((40, 3, 4))
    reference = rng.standard_normal((40, 3, 60))
    half = np.repeat([0, 1], 20)
    return reps, reference, half


def test_noise_and_evaluation_lines_are_disjoint():
    reps, reference, half = _split_example()
    before = pdata.halves_with_noise(reps, reference, half)
    changed = reps.copy()
    changed[half == 0, 1] += 100.0  # the first half's own replicate differences
    changed_reference = reference.copy()
    changed_reference[half == 0, 1] += 100.0
    after = pdata.halves_with_noise(changed, changed_reference, half)
    assert len(before) == 2
    np.testing.assert_array_equal(after[0][0], changed[half == 0])
    for key in ("smooth", "unsmoothed", "per_measurement", "full"):
        np.testing.assert_array_equal(after[0][1][key], before[0][1][key])
        assert not np.allclose(after[1][1][key], before[1][1][key])


def test_resampling_never_moves_a_line_between_halves():
    _, _, half = _split_example()
    index = pdata.resample_within(half, np.random.default_rng(0))
    np.testing.assert_array_equal(half[index], half)
    assert len(np.unique(index)) < len(index)
