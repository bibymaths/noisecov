"""Small bridges from upstream uncertainty models."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


def posterior_samples_to_gaussian(
    posterior_samples: ArrayLike,
    *,
    ddof: int = 1,
    acknowledge_shrinkage: bool = False,
) -> tuple[FloatArray, FloatArray]:
    """Summarize posterior draws as cell-feature means and standard deviations.

    .. warning::

       Do not pass the returned ``mean`` and ``sd`` to the corrected, maximum
       likelihood or factor estimators as measurements and measurement errors.
       Those estimators assume ``x = truth + independent noise``. A posterior
       mean is already shrunk toward the prior, so subtracting the posterior
       variance removes it a second time and the result can be worse than using the
       means uncorrected. See ``docs/single-cell.md``.

    Parameters
    ----------
    posterior_samples
        Array with shape ``(n_draws, n_cells, n_features)``. The sampled
        quantity and its scale must be scientifically defined upstream.
    ddof
        Delta degrees of freedom for the standard deviation.
    acknowledge_shrinkage
        Must be ``True``. It records that the caller has read the warning above.

    Returns
    -------
    mean, sd
        Arrays with shape ``(n_cells, n_features)``.

    Notes
    -----
    This lossy approximation discards posterior error correlations and does not
    turn count-level variability into Gaussian measurement error. It is useful
    only when marginal Gaussian summaries are appropriate for the chosen
    posterior quantity.
    """
    if not acknowledge_shrinkage:
        raise ValueError(
            "Posterior means are shrunk toward the prior, so they and their standard "
            "deviations are not valid measurements and measurement errors for the "
            "noise-aware estimators. Pass acknowledge_shrinkage=True to summarize "
            "the draws for another purpose."
        )
    samples = np.asarray(posterior_samples, dtype=np.float64)
    if samples.ndim != 3:
        raise ValueError("posterior_samples must have shape (draws, cells, features).")
    if samples.shape[0] <= ddof:
        raise ValueError("n_draws must be greater than ddof.")
    if not np.all(np.isfinite(samples)):
        raise ValueError("posterior_samples must contain only finite values.")
    return samples.mean(axis=0), samples.std(axis=0, ddof=ddof)
