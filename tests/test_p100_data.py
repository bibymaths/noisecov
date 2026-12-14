"""The LINCS P100 replicate design, checked on synthetic input."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/real_data"))
import p100_data as pdata


def record(plate, compound, well):
    return {
        "inst_id": f"{plate}-{compound}-{well}",
        "det_plate": plate,
        "cell_id": "c" + plate,
        "pert_iname": compound,
        "pert_dose": "1.0",
    }


def test_triples_are_distinct_wells_of_one_condition_on_one_plate():
    records = [record(p, c, w) for p in "AB" for c in ("x", "y") for w in range(4)]
    records += [record("A", "z", w) for w in range(2)]  # too few replicates
    plates, triples = pdata.select_triples(records, np.random.default_rng(0))
    assert plates == ["A", "A", "B", "B"]
    for plate, triple in zip(plates, triples, strict=True):
        assert len(set(triple)) == 3
        assert len({t.rsplit("-", 1)[0] for t in triple}) == 1
        assert triple[0].startswith(plate)


def test_every_plate_is_split_between_the_halves():
    plate = np.repeat(["A", "B", "C"], 10)
    half = pdata.split_within(plate, np.random.default_rng(0))
    for name in "ABC":
        assert half[plate == name].sum() == 5


def test_cross_covariance_recovers_the_truth_despite_plate_offsets():
    rng = np.random.default_rng(1)
    Sigma = np.array([[1.0, 0.6], [0.6, 1.0]])
    plate = np.repeat(np.arange(4), 5000)
    offsets = rng.normal(scale=5.0, size=(4, 2))[plate]
    Z = rng.multivariate_normal(np.zeros(2), Sigma, plate.size) + offsets
    second, third = (Z + rng.normal(scale=0.7, size=Z.shape) for _ in range(2))
    reference = pdata.within_plate_cross_covariance(second, third, plate)
    np.testing.assert_allclose(reference, Sigma, atol=0.04)
    own = pdata.within_plate_cross_covariance(second, second, plate)
    np.testing.assert_allclose(own, Sigma + 0.49 * np.eye(2), atol=0.04)


def test_noise_for_a_half_does_not_use_that_half():
    rng = np.random.default_rng(2)
    reps = rng.standard_normal((40, 3, 4))
    half = np.repeat([0, 1], 20)
    before = pdata.noise_from_other_half(reps, half)
    reps[half == 0, 1] += 10.0
    after = pdata.noise_from_other_half(reps, half)
    np.testing.assert_array_equal(after[0][0], before[0][0])
    np.testing.assert_array_equal(after[0][1], before[0][1])
    assert after[1][0][0] > before[1][0][0]


def test_column_blocks_group_adjacent_wells():
    assert [pdata.column_block(w) for w in ("A1", "B3", "C4", "H12")] == [0, 0, 1, 3]


def test_rescaling_removes_the_shrinkage_of_resampling_small_groups():
    rng = np.random.default_rng(0)
    group = np.repeat(np.arange(30), 5)
    X = rng.standard_normal((group.size, 2))
    target = np.trace(pdata.within_plate_cross_covariance(X, X, group))
    plain, rescaled = [], []
    for _ in range(400):
        index = np.arange(group.size)
        for name in np.unique(group):
            rows = np.flatnonzero(group == name)
            index[rows] = rng.choice(rows, rows.size)
        sample = X[index]
        wide = pdata.rescale_within(sample, group)
        plain.append(np.trace(pdata.within_plate_cross_covariance(sample, sample, group)))
        rescaled.append(np.trace(pdata.within_plate_cross_covariance(wide, wide, group)))
    assert np.mean(plain) < 0.85 * target
    np.testing.assert_allclose(np.mean(rescaled), target, rtol=0.03)


def test_residuals_for_likelihood_models_keep_the_unbiased_scale():
    rng = np.random.default_rng(1)
    plate = np.repeat(np.arange(6), 4)
    X = rng.standard_normal((plate.size, 3))
    scaled = pdata.centred_for_likelihood(X, plate)
    np.testing.assert_allclose(
        scaled.T @ scaled / plate.size,
        pdata.within_plate_cross_covariance(X, X, plate),
    )
