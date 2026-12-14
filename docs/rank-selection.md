# Choosing the number of factors

```python
choice = nc.select_n_factors(X, sd, range(1, 9))  # 5-fold held-out likelihood
choice.n_factors, choice.scores
nc.select_n_factors(X, sd, range(1, 9), method="bic")
```

If the chosen rank is the largest candidate, extend the grid.

## Simulation with known rank

20 features, a low-rank-plus-diagonal latent covariance, heteroscedastic noise (scale 0.7),
candidates 1 to 8, 20 seeds per condition (`benchmarks/rank_selection.py`).

<!-- BEGIN rank-selection -->

| True rank, observations | Held-out likelihood: exact | chosen (seeds) | BIC: exact | chosen (seeds) |
| --- | ---: | ---: | ---: | ---: |
| 2, 200 | 95% | 2 (19), 3 (1) | 100% | 2 (20) |
| 2, 1000 | 100% | 2 (20) | 100% | 2 (20) |
| 2, 5000 | 100% | 2 (20) | 100% | 2 (20) |
| 4, 200 | 100% | 4 (20) | 100% | 4 (20) |
| 4, 1000 | 100% | 4 (20) | 100% | 4 (20) |
| 4, 5000 | 100% | 4 (20) | 100% | 4 (20) |
| 6, 200 | 95% | 5 (1), 6 (19) | 80% | 5 (4), 6 (16) |
| 6, 1000 | 100% | 6 (20) | 95% | 5 (1), 6 (19) |
| 6, 5000 | 95% | 6 (19), 7 (1) | 100% | 6 (20) |

<!-- END rank-selection -->

BIC's misses were all one factor too few, at rank 6 with the smaller samples. The held-out
likelihood missed once in each of three conditions, in both directions. With 20 seeds, one seed
is 5 percentage points.

This is the easy case: the data come from the factor model, the noise is moderate and `sd` is
exact. It does not show what happens when the latent covariance has no clear low rank, when
there are weak factors, or when errors are correlated between features. BIC's justification is
not established for this model (see [theory](theory.md)).
