"""Refactored estimators must reproduce the frozen pre-refactor outputs.

Tolerances:

- Objective and gradient at a fixed point, and closed-form estimators: relative 1e-9.
  These involve no iteration; differences can only come from the order of floating-point
  operations.
- Fitted ML and factor results: absolute 2e-5. L-BFGS-B can take a different path after
  rounding-level differences and stop at a slightly different point near the optimum.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
from cases import PATH, outputs

FROZEN = dict(np.load(PATH))


@pytest.fixture(scope="module")
def current():
    return outputs()


@pytest.mark.parametrize("name", sorted(FROZEN))
def test_matches_frozen_output(current, name):
    iterative = name.startswith(("mle_", "factor_"))
    tolerance = {"rtol": 0, "atol": 2e-5} if iterative else {"rtol": 1e-9, "atol": 1e-11}
    np.testing.assert_allclose(current[name], FROZEN[name], **tolerance)
