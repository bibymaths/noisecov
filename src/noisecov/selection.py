"""Choosing the number of latent factors."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike

from ._validation import as_dense_2d, validate_X_sd
from .factor import HeteroscedasticFactorAnalysis


@dataclass(frozen=True)
class RankSelection:
    """The chosen rank and the criterion value of every candidate.

    For ``method="cv"`` the score is the mean held-out log likelihood (higher is
    better); for ``method="bic"`` it is BIC (lower is better).
    """

    n_factors: int
    scores: dict[int, float]
    method: str


def select_n_factors(
    X: ArrayLike,
    sd: ArrayLike,
    ranks: Iterable[int],
    *,
    method: Literal["cv", "bic"] = "cv",
    folds: int = 5,
    covariates: ArrayLike | None = None,
    random_state: int = 0,
    **model_kwargs: Any,
) -> RankSelection:
    """Choose ``n_factors`` for :class:`HeteroscedasticFactorAnalysis`.

    Parameters
    ----------
    ranks
        Candidate numbers of factors. If the winner is the largest candidate, extend
        the grid before relying on it.
    method
        ``"cv"`` scores held-out observations with :meth:`~HeteroscedasticFactorAnalysis.score`.
        ``"bic"`` uses ``-2 log L + k log C`` with ``k`` counting loadings up to rotation,
        uniquenesses and mean-model coefficients. BIC's large-sample justification is
        not established for this model here; see ``docs/theory.md``.
    model_kwargs
        Passed to the factor model.
    """
    candidates = sorted({int(rank) for rank in ranks})
    if not candidates:
        raise ValueError("ranks must contain at least one candidate.")
    if method not in {"cv", "bic"}:
        raise ValueError("method must be 'cv' or 'bic'.")
    X_array, sd_array = validate_X_sd(X, sd)
    n_observations, n_features = X_array.shape
    Q = None if covariates is None else as_dense_2d(covariates, name="covariates")
    if method == "cv" and not 2 <= folds <= n_observations // 2:
        raise ValueError(
            "folds must be at least 2 and leave at least two observations in every test fold."
        )
    assignment = np.random.default_rng(random_state).permutation(n_observations) % folds

    scores: dict[int, float] = {}
    for rank in candidates:
        if method == "bic":
            model = HeteroscedasticFactorAnalysis(rank, **model_kwargs).fit(
                X_array, sd_array, covariates=Q
            )
            parameters = (
                n_features * rank - rank * (rank - 1) // 2 + n_features + model.coefficients_.size
            )
            scores[rank] = float(
                2 * model.negative_log_likelihood_ + parameters * np.log(n_observations)
            )
            continue
        total = 0.0
        for fold in range(folds):
            test = assignment == fold
            train = ~test
            model = HeteroscedasticFactorAnalysis(rank, **model_kwargs).fit(
                X_array[train], sd_array[train], covariates=None if Q is None else Q[train]
            )
            total += test.sum() * model.score(
                X_array[test], sd_array[test], covariates=None if Q is None else Q[test]
            )
        scores[rank] = float(total / n_observations)
    best = (max if method == "cv" else min)(scores, key=lambda rank: scores[rank])
    return RankSelection(best, scores, method)
