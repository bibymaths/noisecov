from __future__ import annotations

import numpy as np
import pytest

from noisecov import posterior_samples_to_gaussian


def test_posterior_sample_summary() -> None:
    samples = np.arange(60.0).reshape(5, 4, 3)
    mean, sd = posterior_samples_to_gaussian(samples, acknowledge_shrinkage=True)
    assert np.allclose(mean, samples.mean(axis=0))
    assert np.allclose(sd, samples.std(axis=0, ddof=1))
    with pytest.raises(ValueError, match="shape"):
        posterior_samples_to_gaussian(samples[0], acknowledge_shrinkage=True)
    with pytest.raises(ValueError, match="greater"):
        posterior_samples_to_gaussian(samples[:1], acknowledge_shrinkage=True)


def test_posterior_summary_requires_acknowledgement() -> None:
    samples = np.arange(60.0).reshape(5, 4, 3)
    with pytest.raises(ValueError, match="acknowledge_shrinkage"):
        posterior_samples_to_gaussian(samples)
