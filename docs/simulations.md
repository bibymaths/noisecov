# Simulations and scientific validation

The simulator returns noisy observations, their exact standard deviations, latent draws, and
known $\Sigma_{\text{true}}$:

```python
sim = simulate_measurement_error(
    n_cells=5000,
    n_features=30,
    covariance="block",
    noise="gene_cell",
    random_state=19,
)
```

Available covariance families are block, low-rank, sparse, and diagonal. Noise can vary by
gene, cell, both, or independently for each cell-feature pair.

The package provides relative Frobenius error, spectral error, correlation RMSE and principal
subspace angle as metrics; the experiments below report relative Frobenius error and
correlation RMSE. Recovery tests use tolerances rather than exact equality.

Recovery tests in the test suite use one or a few seeds. The experiments below use many more. All tables are generated from the committed JSON by `benchmarks/render_docs.py`.
Run each script from a clone of the repository.

## Repeated-seed experiment

1,500 cells, 10 features, block covariance, `gene_cell` noise with `noise_scale=0.9`, seeds
0 to 99. Script: [`benchmarks/multi_seed.py`](https://github.com/bibymaths/noisecov/blob/main/benchmarks/multi_seed.py); raw output:
[`multi_seed_metrics.json`](https://github.com/bibymaths/noisecov/blob/main/results/multi_seed_metrics.json).

The block covariance with 10 features has two blocks, so the factor model's rank of 2 is the
true rank. That favours it; see the sweep below for what happens when the rank is wrong.

<!-- BEGIN headline -->

| Estimator | Rel. Frobenius, median [IQR] | mean ± sd | Correlation RMSE, median [IQR] | mean ± sd | Converged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 0.362 [0.312, 0.422] | 0.370 ± 0.083 | 0.161 [0.147, 0.176] | 0.161 ± 0.020 | n/a |
| Corrected | 0.082 [0.073, 0.093] | 0.084 ± 0.015 | 0.040 [0.035, 0.046] | 0.041 ± 0.009 | n/a |
| ML | 0.072 [0.065, 0.085] | 0.074 ± 0.015 | 0.033 [0.028, 0.037] | 0.033 ± 0.007 | 100% |
| Factor (rank 2) | 0.071 [0.061, 0.079] | 0.072 ± 0.016 | 0.029 [0.024, 0.033] | 0.030 ± 0.008 | 100% |

<!-- END headline -->

"Converged" means the optimizer's own stopping criterion was met, not that the fit is at the
optimum. The same 100 datasets refitted with much tighter tolerances (relative Frobenius
error, median [IQR]):

<!-- BEGIN tolerance -->

| Estimator | Demo tolerances | Tight tolerances | Converged (tight) |
| --- | ---: | ---: | ---: |
| ML | 0.072 [0.065, 0.085] | 0.072 [0.065, 0.085] | 100% |
| Factor (rank 2) | 0.071 [0.061, 0.079] | 0.068 [0.060, 0.080] | 100% |

<!-- END tolerance -->

The factor model's error moves with the tolerance, so small differences between the maximum
likelihood and factor rows depend on the stopping rule.

`examples/ground_truth_demo.py` is the single-seed illustration (seed 2026). It is a harder
draw than typical: all four estimators have a larger error on it than their 100-seed median.

## Scaling and robustness sweep

30 seeds per condition. Script: [`benchmarks/sweep.py`](https://github.com/bibymaths/noisecov/blob/main/benchmarks/sweep.py); raw output:
[`sweep_metrics.json`](https://github.com/bibymaths/noisecov/blob/main/results/sweep_metrics.json). Unless stated, noise is `gene_cell`
with `noise_scale=0.9` and the estimators receive the true `sd`. ML and factor fits use
`tolerance` 1e-6 and 1e-5 with up to 1,000 iterations.

### Where noise-aware estimation wins and loses

- **Correct `sd`, block covariance:** corrected, ML and the factor model with the right rank
  have lower median Frobenius error than naive in every condition. ML is lower than
  corrected, or equal when the error bars are all the same.
- **The factor model depends heavily on the rank.** With rank fixed at 2
  and a true rank above 2 (G of 25 or more in the block family), it is worse than every other
  estimator, including naive. `rank = G/5` is the true number of blocks, which a real analysis
  would not know.
- **Sparse covariance:** naive has a *lower* correlation RMSE than all noise-aware estimators,
  although its Frobenius error is several times larger. When true correlations are mostly
  near zero, the attenuation in naive correlations happens to help.
- **`sd` overstated by 2x:** this is a loss. The corrected estimator has larger median
  Frobenius error than naive, and every noise-aware estimator has worse correlation RMSE than
  naive. The raw corrected matrix was indefinite in every seed. ML and factor still beat naive
  on Frobenius error.
- **`sd` understated by 0.5x:** the noise-aware estimators still beat naive on both metrics,
  but lose most of their advantage.
- **Few cells:** at C = 200 and G = 25 the raw corrected matrix was indefinite in every seed.
  That column is then the PSD-clipped estimate, which is a regularized quantity.
- **No heteroscedasticity (h = 0):** ML and corrected give essentially the same error, as
  expected when every cell has the same `D`.

In the share-of-seeds tables, estimators that tie are all counted, so a row can exceed 100%.
At G = 10, rank G/5 is rank 2: the two factor columns are the same fit.

### Features (C = 1500)

<!-- BEGIN sweep-features -->

Relative Frobenius error, median [IQR]:

| Features G (C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.361 [0.303, 0.403] | 0.080 [0.071, 0.091] | 0.069 [0.064, 0.081] | 0.068 [0.060, 0.076] | 0.068 [0.060, 0.076] |
| 25 | 0.390 [0.345, 0.431] | 0.123 [0.116, 0.129] | 0.111 [0.103, 0.113] | 0.471 [0.469, 0.473] | 0.101 [0.096, 0.108] |
| 50 | 0.417 [0.385, 0.453] | 0.172 [0.165, 0.180] | 0.154 [0.148, 0.158] | 0.626 [0.626, 0.628] | 0.141 [0.137, 0.147] |
| 100 | 0.444 [0.426, 0.458] | 0.240 [0.235, 0.247] | 0.216 [0.211, 0.220] | 0.711 [0.710, 0.714] | 0.198 [0.195, 0.202] |

Correlation RMSE, median (n = seeds where it is defined, if not all):

| Features G (C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.162 | 0.039 | 0.033 | 0.029 | 0.029 |
| 25 | 0.101 | 0.041 | 0.036 | 0.207 | 0.032 |
| 50 | 0.074 | 0.042 | 0.038 | 0.167 | 0.033 |
| 100 | 0.055 | 0.042 | 0.038 | 0.124 | 0.034 |

Share of seeds where each estimator had the lowest Frobenius error:

| Features G (C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 10 | 0% | 0% | 43% | 57% | 57% |
| 25 | 0% | 0% | 0% | 0% | 100% |
| 50 | 0% | 0% | 0% | 0% | 100% |
| 100 | 0% | 0% | 0% | 0% | 100% |

Diagnostics:

| Features G (C = 1500) | sd p90/p10 | median sd | Raw corrected indefinite | ML converged | Factor (rank 2) converged | Factor (rank G/5) converged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 3.1 | 0.67 | 0% | 100% | 100% | 100% |
| 25 | 3.2 | 0.66 | 3% | 100% | 100% | 100% |
| 50 | 3.3 | 0.66 | 50% | 100% | 100% | 100% |
| 100 | 3.3 | 0.67 | 100% | 100% | 100% | 100% |

<!-- END sweep-features -->

### Cells (G = 25)

<!-- BEGIN sweep-cells -->

Relative Frobenius error, median [IQR]:

| Cells C (G = 25) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 | 0.488 [0.463, 0.556] | 0.336 [0.306, 0.343] | 0.292 [0.274, 0.311] | 0.519 [0.506, 0.564] | 0.271 [0.255, 0.292] |
| 500 | 0.432 [0.405, 0.459] | 0.212 [0.190, 0.224] | 0.184 [0.167, 0.201] | 0.486 [0.480, 0.490] | 0.170 [0.152, 0.187] |
| 1500 | 0.390 [0.345, 0.431] | 0.123 [0.116, 0.129] | 0.111 [0.103, 0.113] | 0.471 [0.469, 0.473] | 0.101 [0.096, 0.108] |
| 5000 | 0.366 [0.331, 0.405] | 0.066 [0.063, 0.070] | 0.059 [0.055, 0.062] | 0.465 [0.465, 0.466] | 0.057 [0.052, 0.061] |

Correlation RMSE, median (n = seeds where it is defined, if not all):

| Cells C (G = 25) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 | 0.121 | 0.108 | 0.098 | 0.214 | 0.089 |
| 500 | 0.106 | 0.071 | 0.061 | 0.208 | 0.054 |
| 1500 | 0.101 | 0.041 | 0.036 | 0.207 | 0.032 |
| 5000 | 0.099 | 0.022 | 0.019 | 0.206 | 0.017 |

Share of seeds where each estimator had the lowest Frobenius error:

| Cells C (G = 25) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 200 | 0% | 0% | 0% | 0% | 100% |
| 500 | 0% | 0% | 0% | 0% | 100% |
| 1500 | 0% | 0% | 0% | 0% | 100% |
| 5000 | 0% | 0% | 23% | 0% | 77% |

Diagnostics:

| Cells C (G = 25) | sd p90/p10 | median sd | Raw corrected indefinite | ML converged | Factor (rank 2) converged | Factor (rank G/5) converged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 200 | 3.3 | 0.67 | 100% | 100% | 100% | 100% |
| 500 | 3.2 | 0.67 | 67% | 100% | 100% | 100% |
| 1500 | 3.2 | 0.66 | 3% | 100% | 100% | 100% |
| 5000 | 3.2 | 0.67 | 0% | 100% | 100% | 100% |

<!-- END sweep-cells -->

### Strength of heteroscedasticity

The log standard deviation is `h` times a sum of cell, feature and entry effects, and the
root-mean-square `sd` is held at 0.83. Compare estimators **within** a row. The trend down the
rows is confounded: with the root-mean-square fixed, a wider spread makes the typical entry much
less noisy (see the median `sd` column), so the data carry more information at large `h`.

<!-- BEGIN sweep-heteroscedasticity -->

Relative Frobenius error, median [IQR]:

| Strength h (G = 10, C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.332 [0.319, 0.345] | 0.079 [0.070, 0.091] | 0.079 [0.070, 0.091] | 0.075 [0.064, 0.089] | 0.075 [0.064, 0.089] |
| 0.5 | 0.339 [0.334, 0.354] | 0.079 [0.070, 0.090] | 0.076 [0.068, 0.088] | 0.073 [0.064, 0.086] | 0.073 [0.064, 0.086] |
| 1 | 0.363 [0.353, 0.380] | 0.083 [0.073, 0.095] | 0.071 [0.064, 0.082] | 0.070 [0.060, 0.080] | 0.070 [0.060, 0.080] |
| 2 | 0.435 [0.411, 0.474] | 0.096 [0.087, 0.117] | 0.065 [0.055, 0.075] | 0.062 [0.052, 0.072] | 0.062 [0.052, 0.072] |
| 3 | 0.493 [0.452, 0.609] | 0.144 [0.117, 0.188] | 0.072 [0.054, 0.083] | 0.061 [0.050, 0.071] | 0.061 [0.050, 0.071] |

Correlation RMSE, median (n = seeds where it is defined, if not all):

| Strength h (G = 10, C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.167 | 0.037 | 0.037 | 0.033 | 0.033 |
| 0.5 | 0.166 | 0.039 | 0.035 | 0.031 | 0.031 |
| 1 | 0.164 | 0.042 | 0.032 | 0.028 | 0.028 |
| 2 | 0.156 | 0.056 | 0.027 | 0.023 | 0.023 |
| 3 | 0.150 | 0.079 | 0.042 | 0.021 | 0.021 |

Share of seeds where each estimator had the lowest Frobenius error:

| Strength h (G = 10, C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0% | 0% | 43% | 57% | 57% |
| 0.5 | 0% | 7% | 30% | 63% | 63% |
| 1 | 0% | 3% | 33% | 63% | 63% |
| 2 | 0% | 0% | 53% | 47% | 47% |
| 3 | 0% | 0% | 33% | 67% | 67% |

Diagnostics:

| Strength h (G = 10, C = 1500) | sd p90/p10 | median sd | Raw corrected indefinite | ML converged | Factor (rank 2) converged | Factor (rank G/5) converged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1.0 | 0.83 | 0% | 100% | 100% | 100% |
| 0.5 | 1.8 | 0.79 | 0% | 100% | 100% | 100% |
| 1 | 3.1 | 0.68 | 0% | 100% | 100% | 100% |
| 2 | 9.8 | 0.38 | 13% | 100% | 100% | 100% |
| 3 | 30.6 | 0.15 | 60% | 100% | 100% | 100% |

<!-- END sweep-heteroscedasticity -->

### Misspecified `sd`

The data are generated with `sd`; the estimators receive the stated multiple of it.

<!-- BEGIN sweep-misspecification -->

Relative Frobenius error, median [IQR]:

| sd factor (G = 10, C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5x | 0.361 [0.303, 0.403] | 0.279 [0.234, 0.312] | 0.232 [0.202, 0.260] | 0.242 [0.206, 0.265] | 0.242 [0.206, 0.265] |
| 1x | 0.361 [0.303, 0.403] | 0.080 [0.071, 0.091] | 0.069 [0.064, 0.081] | 0.068 [0.060, 0.076] | 0.068 [0.060, 0.076] |
| 2x | 0.361 [0.303, 0.403] | 0.466 [0.402, 0.511] | 0.305 [0.253, 0.331] | 0.314 [0.260, 0.335] | 0.314 [0.260, 0.335] |

Correlation RMSE, median (n = seeds where it is defined, if not all):

| sd factor (G = 10, C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5x | 0.162 | 0.138 | 0.122 | 0.119 | 0.119 |
| 1x | 0.162 | 0.039 | 0.033 | 0.029 | 0.029 |
| 2x | 0.162 | 0.240 | 0.234 | 0.227 | 0.227 |

Share of seeds where each estimator had the lowest Frobenius error:

| sd factor (G = 10, C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5x | 0% | 0% | 100% | 0% | 0% |
| 1x | 0% | 0% | 43% | 57% | 57% |
| 2x | 13% | 0% | 83% | 3% | 3% |

Diagnostics:

| sd factor (G = 10, C = 1500) | sd p90/p10 | median sd | Raw corrected indefinite | ML converged | Factor (rank 2) converged | Factor (rank G/5) converged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5x | 3.1 | 0.67 | 0% | 100% | 100% | 100% |
| 1x | 3.1 | 0.67 | 0% | 100% | 100% | 100% |
| 2x | 3.1 | 0.67 | 100% | 100% | 100% | 100% |

<!-- END sweep-misspecification -->

### Latent covariance structure

<!-- BEGIN sweep-structure -->

Relative Frobenius error, median [IQR]:

| Latent covariance (G = 25, C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| block | 0.390 [0.345, 0.431] | 0.123 [0.116, 0.129] | 0.111 [0.103, 0.113] | 0.471 [0.469, 0.473] | 0.101 [0.096, 0.108] |
| sparse | 0.812 [0.783, 0.880] | 0.228 [0.214, 0.236] | 0.198 [0.190, 0.205] | 0.213 [0.200, 0.218] | 0.208 [0.201, 0.215] |

Correlation RMSE, median (n = seeds where it is defined, if not all):

| Latent covariance (G = 25, C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| block | 0.101 | 0.041 | 0.036 | 0.207 | 0.032 |
| sparse | 0.031 | 0.045 | 0.040 | 0.043 | 0.042 |

Share of seeds where each estimator had the lowest Frobenius error:

| Latent covariance (G = 25, C = 1500) | Naive | Corrected | ML | Factor (rank 2) | Factor (rank G/5) |
| --- | ---: | ---: | ---: | ---: | ---: |
| block | 0% | 0% | 0% | 0% | 100% |
| sparse | 0% | 0% | 73% | 20% | 7% |

Diagnostics:

| Latent covariance (G = 25, C = 1500) | sd p90/p10 | median sd | Raw corrected indefinite | ML converged | Factor (rank 2) converged | Factor (rank G/5) converged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| block | 3.2 | 0.66 | 3% | 100% | 100% | 100% |
| sparse | 3.2 | 0.67 | 0% | 100% | 100% | 100% |

<!-- END sweep-structure -->

### Not covered

Non-Gaussian latent values or errors, correlated errors, covariates, missing values and `sd`
estimated from replicates are not part of this sweep. The sweep does not measure run time.
