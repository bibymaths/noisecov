# Real data: replicate proteomics

A test of the estimators on the ProCan-DepMapSanger proteomics replicates
([Gonçalves et al., 2022](https://doi.org/10.1016/j.ccell.2022.06.010);
[data record](https://doi.org/10.6084/m9.figshare.19345397)). The figshare record states no
licence, so this repository holds only the scripts and summary statistics. See
`data/README.md`.

**In short:** correcting with a per-protein (diagonal) `sd` helped a little. The replicate
noise is correlated between proteins, and subtracting a full noise covariance helped much more.

## Design

For each cell line with three or more peptide preparations, one run was taken from each of
three preparations, in random order:

- **r1** is the data the estimators see;
- **r2 and r3** give the noise model and the reference `Cov(r2, r3)`.

The noise model is cross-fitted: the one applied to a cell line is built from the r2 − r3
differences of the *other* half of the lines. Noise that is independent between preparations
cancels in the reference. It is still an estimate from a finite sample, not the truth, and
anything the three preparations share counts as signal.

Proteins observed in at least 98% of the triples were split by mean intensity into thirds, and
100 were drawn from each. **Low, mid and high are thirds of these mostly-observed proteins, not
of the proteome:** dividing all proteins that way was not possible without imputation. Within
a stratum, cell lines with any missing value were dropped, which is unlikely to be random.

<!-- BEGIN procan-data -->

| Stratum | Proteins | Cell lines used | Cell lines dropped | Mean log2 intensity | Factor rank chosen |
| --- | ---: | ---: | ---: | ---: | ---: |
| low | 100 | 638 | 291 | 5.16 | 30 |
| mid | 100 | 744 | 185 | 6.29 | 30 |
| high | 100 | 881 | 48 | 7.94 | 30 |

<!-- END procan-data -->

## The noise

<!-- BEGIN procan-noise -->

| Noise diagnostic | low | mid | high |
| --- | ---: | ---: | ---: |
| Share of protein pairs with noise correlation above 0.2 in size | 32% | 41% | 53% |
| Same, after permuting cell lines separately per protein | 0% | 0% | 0% |
| Median noise variance / total variance of the estimation run | 25% | 17% | 18% |
| Standardised replicate differences: sd | 1.02 | 1.01 | 0.98 |
| Standardised replicate differences: excess kurtosis | 3.0 | 4.5 | 3.2 |
| Share beyond 3 (Gaussian: 0.27%) | 1.2% | 1.3% | 1.2% |

<!-- END procan-noise -->

The scale of the cross-fitted `sd` matches the replicate differences, but two assumptions of
the diagonal Gaussian model fail: errors are correlated between proteins, and their tails are
much heavier than Gaussian.

![Noise correlation, standardised differences and noise variance by stratum](images/procan/assumptions.png)

The middle row shows values between −6 and 6 only.

## Error against the reference

Lower is better for the first three tables and higher for the fourth; 1 is ideal for the
trace ratio. Every raw corrected matrix was indefinite, so all corrected estimates are
eigenvalue-clipped.

<!-- BEGIN procan-point -->

| Relative Frobenius error | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.257 | 0.228 | 0.177 |
| Corrected (diagonal) | 0.237 | 0.215 | 0.169 |
| Corrected, unsmoothed sd | 0.233 | 0.208 | 0.166 |
| Corrected, per-measurement sd | 0.237 | 0.215 | 0.169 |
| ML (diagonal) | 0.236 | 0.214 | 0.169 |
| Factor (diagonal) | 0.239 | 0.216 | 0.169 |
| Corrected (full noise covariance) | 0.130 | 0.102 | 0.067 |
| ML (full noise covariance) | 0.144 | 0.107 | 0.070 |

| Relative Frobenius error, off-diagonal only | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.250 | 0.227 | 0.176 |
| Corrected (diagonal) | 0.247 | 0.225 | 0.174 |
| Corrected, unsmoothed sd | 0.246 | 0.221 | 0.173 |
| Corrected, per-measurement sd | 0.247 | 0.225 | 0.174 |
| ML (diagonal) | 0.246 | 0.224 | 0.173 |
| Factor (diagonal) | 0.249 | 0.227 | 0.174 |
| Corrected (full noise covariance) | 0.136 | 0.107 | 0.069 |
| ML (full noise covariance) | 0.150 | 0.112 | 0.072 |

| Correlation RMSE | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.086 | 0.086 | 0.089 |
| Corrected (diagonal) | 0.080 | 0.085 | 0.087 |
| Corrected, unsmoothed sd | 0.078 | 0.081 | 0.082 |
| Corrected, per-measurement sd | 0.080 | 0.086 | 0.087 |
| ML (diagonal) | 0.080 | 0.085 | 0.087 |
| Factor (diagonal) | 0.086 | 0.088 | 0.090 |
| Corrected (full noise covariance) | 0.046 | 0.040 | 0.032 |
| ML (full noise covariance) | 0.049 | 0.042 | 0.034 |

| Off-diagonal Spearman | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.971 | 0.965 | 0.972 |
| Corrected (diagonal) | 0.971 | 0.965 | 0.971 |
| Corrected, unsmoothed sd | 0.971 | 0.966 | 0.971 |
| Corrected, per-measurement sd | 0.971 | 0.965 | 0.971 |
| ML (diagonal) | 0.970 | 0.965 | 0.971 |
| Factor (diagonal) | 0.969 | 0.964 | 0.970 |
| Corrected (full noise covariance) | 0.988 | 0.991 | 0.995 |
| ML (full noise covariance) | 0.987 | 0.990 | 0.994 |

| Trace / reference trace | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 1.312 | 1.245 | 1.215 |
| Corrected (diagonal) | 1.052 | 1.056 | 1.055 |
| Corrected, unsmoothed sd | 1.043 | 1.064 | 1.059 |
| Corrected, per-measurement sd | 1.053 | 1.048 | 1.057 |
| ML (diagonal) | 1.050 | 1.055 | 1.054 |
| Factor (diagonal) | 1.035 | 1.047 | 1.047 |
| Corrected (full noise covariance) | 1.015 | 1.030 | 1.020 |
| ML (full noise covariance) | 1.053 | 1.050 | 1.036 |

<!-- END procan-point -->

### Differences from naive

Bootstrap over cell lines (200 resamples), median and 95% interval of the paired difference.
Negative is better for the first two, positive for Spearman. The noise estimates are not
refitted inside the bootstrap, so their uncertainty is not included.

<!-- BEGIN procan-bootstrap -->

| Relative Frobenius error minus naive | low | mid | high |
| --- | ---: | ---: | ---: |
| Corrected (diagonal) | -0.019 [-0.021, -0.017] | -0.012 [-0.013, -0.011] | -0.008 [-0.009, -0.007] |
| Corrected, unsmoothed sd | -0.023 [-0.025, -0.020] | -0.018 [-0.020, -0.016] | -0.011 [-0.012, -0.010] |
| Corrected, per-measurement sd | -0.019 [-0.021, -0.017] | -0.012 [-0.014, -0.011] | -0.008 [-0.009, -0.007] |
| ML (diagonal) | -0.019 [-0.022, -0.017] | -0.013 [-0.014, -0.011] | -0.008 [-0.009, -0.007] |
| Factor (diagonal) | -0.017 [-0.020, -0.015] | -0.010 [-0.012, -0.009] | -0.007 [-0.008, -0.006] |
| Corrected (full noise covariance) | -0.105 [-0.133, -0.074] | -0.109 [-0.133, -0.079] | -0.095 [-0.115, -0.071] |

| Correlation RMSE minus naive | low | mid | high |
| --- | ---: | ---: | ---: |
| Corrected (diagonal) | -0.006 [-0.011, -0.001] | -0.002 [-0.005, +0.001] | -0.003 [-0.006, +0.001] |
| Corrected, unsmoothed sd | -0.008 [-0.013, -0.003] | -0.005 [-0.009, -0.001] | -0.007 [-0.010, -0.004] |
| Corrected, per-measurement sd | -0.007 [-0.011, -0.002] | -0.001 [-0.005, +0.002] | -0.003 [-0.006, +0.001] |
| ML (diagonal) | -0.006 [-0.011, -0.001] | -0.002 [-0.005, +0.001] | -0.003 [-0.006, +0.001] |
| Factor (diagonal) | -0.001 [-0.006, +0.005] | +0.002 [-0.002, +0.005] | +0.000 [-0.004, +0.004] |
| Corrected (full noise covariance) | -0.031 [-0.037, -0.022] | -0.038 [-0.045, -0.024] | -0.049 [-0.055, -0.038] |

| Off-diagonal Spearman minus naive | low | mid | high |
| --- | ---: | ---: | ---: |
| Corrected (diagonal) | -0.001 [-0.001, +0.000] | -0.000 [-0.001, +0.000] | -0.001 [-0.001, -0.001] |
| Corrected, unsmoothed sd | -0.000 [-0.001, +0.000] | +0.000 [-0.001, +0.001] | -0.000 [-0.001, +0.000] |
| Corrected, per-measurement sd | -0.001 [-0.001, +0.000] | -0.000 [-0.001, +0.000] | -0.001 [-0.001, -0.001] |
| ML (diagonal) | -0.001 [-0.001, +0.000] | -0.000 [-0.001, +0.000] | -0.001 [-0.002, -0.001] |
| Factor (diagonal) | -0.002 [-0.003, -0.001] | -0.001 [-0.002, -0.001] | -0.002 [-0.002, -0.001] |
| Corrected (full noise covariance) | +0.016 [+0.007, +0.023] | +0.024 [+0.013, +0.033] | +0.022 [+0.015, +0.028] |

<!-- END procan-bootstrap -->

![Paired differences from the naive estimator](images/procan/paired_differences.png)

## Checks

The disjoint halves, the ranks above 30 and the repeated permutations were added after seeing
the results above.

### Do shared replicate errors explain the full-covariance result?

In the main analysis, the noise covariance applied to one half of the lines comes from the r2
and r3 runs that also form the other half's reference. Here the noise covariance comes from one
half, and both the estimate and the reference from the other. The table averages the two
directions. All errors are higher with half the lines; the ordering is unchanged.

<!-- BEGIN procan-disjoint -->

| Relative Frobenius error | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.284 | 0.245 | 0.192 |
| Corrected (diagonal) | 0.266 | 0.233 | 0.184 |
| Corrected, unsmoothed sd | 0.262 | 0.227 | 0.181 |
| Corrected, per-measurement sd | 0.266 | 0.233 | 0.184 |
| ML (diagonal) | 0.264 | 0.232 | 0.183 |
| Factor (diagonal) | 0.267 | 0.234 | 0.184 |
| Corrected (full noise covariance) | 0.191 | 0.143 | 0.102 |
| ML (full noise covariance) | 0.190 | 0.146 | 0.103 |

| Correlation RMSE | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.095 | 0.092 | 0.094 |
| Corrected (diagonal) | 0.089 | 0.090 | 0.091 |
| Corrected, unsmoothed sd | 0.088 | 0.087 | 0.087 |
| Corrected, per-measurement sd | 0.089 | 0.090 | 0.091 |
| ML (diagonal) | 0.089 | 0.090 | 0.091 |
| Factor (diagonal) | 0.095 | 0.094 | 0.094 |
| Corrected (full noise covariance) | 0.071 | 0.058 | 0.051 |
| ML (full noise covariance) | 0.068 | 0.058 | 0.050 |

| Off-diagonal Spearman | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.962 | 0.959 | 0.967 |
| Corrected (diagonal) | 0.961 | 0.959 | 0.966 |
| Corrected, unsmoothed sd | 0.961 | 0.959 | 0.967 |
| Corrected, per-measurement sd | 0.961 | 0.959 | 0.966 |
| ML (diagonal) | 0.961 | 0.959 | 0.966 |
| Factor (diagonal) | 0.960 | 0.958 | 0.965 |
| Corrected (full noise covariance) | 0.974 | 0.981 | 0.987 |
| ML (full noise covariance) | 0.976 | 0.981 | 0.987 |

<!-- END procan-disjoint -->

### Other draws of proteins and replicates

<!-- BEGIN procan-sensitivity -->

| Relative Frobenius error | low, seed 0 | low, seed 1 | low, seed 2 | mid, seed 0 | mid, seed 1 | mid, seed 2 | high, seed 0 | high, seed 1 | high, seed 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive | 0.257 | 0.191 | 0.281 | 0.228 | 0.199 | 0.195 | 0.177 | 0.145 | 0.186 |
| Corrected (diagonal) | 0.237 | 0.171 | 0.260 | 0.215 | 0.189 | 0.185 | 0.169 | 0.138 | 0.179 |
| Corrected (full noise covariance) | 0.130 | 0.112 | 0.137 | 0.102 | 0.077 | 0.086 | 0.067 | 0.062 | 0.078 |

<!-- END procan-sensitivity -->

### Wrong scale of `sd`

The noise estimates were halved or doubled.

<!-- BEGIN procan-scaled -->

| sd used | Estimator | low: Frobenius / corr. RMSE | mid: Frobenius / corr. RMSE | high: Frobenius / corr. RMSE |
| --- | ---: | ---: | ---: | ---: |
| 0.5x | Naive | 0.257 / 0.086 | 0.228 / 0.086 | 0.177 / 0.089 |
| 0.5x | Corrected (diagonal) | 0.250 / 0.078 | 0.223 / 0.081 | 0.174 / 0.083 |
| 0.5x | Corrected (full noise covariance) | 0.212 / 0.073 | 0.185 / 0.074 | 0.142 / 0.075 |
| 1x | Naive | 0.257 / 0.086 | 0.228 / 0.086 | 0.177 / 0.089 |
| 1x | Corrected (diagonal) | 0.237 / 0.080 | 0.215 / 0.085 | 0.169 / 0.087 |
| 1x | Corrected (full noise covariance) | 0.130 / 0.046 | 0.102 / 0.040 | 0.067 / 0.032 |
| 2x | Naive | 0.257 / 0.086 | 0.228 / 0.086 | 0.177 / 0.089 |
| 2x | Corrected (diagonal) | 0.241 / 0.174 | 0.215 / 0.164 | 0.166 / 0.144 |
| 2x | Corrected (full noise covariance) | 0.306 / 0.180 | 0.215 / 0.145 | 0.211 / 0.158 |

<!-- END procan-scaled -->

Doubling `sd` made the correlation RMSE of the corrected estimators clearly worse than doing
nothing, even where the Frobenius error did not show it.

### Number of factors

<!-- BEGIN procan-ranks -->

| Rank: held-out log likelihood | low | mid | high |
| --- | ---: | ---: | ---: |
| 2 | -79.02 | -86.33 | -78.16 |
| 5 | -69.43 | -76.34 | -65.62 |
| 10 | -66.30 | -72.68 | -60.22 |
| 20 | -65.01 | -70.43 | -57.51 |
| 30 | -64.99 | -70.05 | -56.38 |
| 45 | -65.17 | -70.20 | -56.18 |
| 60 | -64.81 | -70.13 | -55.89 |

<!-- END procan-ranks -->

The primary analysis searched ranks up to 30 and chose 30, the edge of the grid, in every
stratum. Going to 60 changed the held-out likelihood little. These data do not identify a
small number of factors.

### Permuted reference

<!-- BEGIN procan-permutations -->

| Median [2.5%, 97.5%] | low | mid | high |
| --- | ---: | ---: | ---: |
| Reference, off-diagonal RMS covariance | 0.104 | 0.142 | 0.201 |
| Permuted reference, same | 0.012 [0.011, 0.015] | 0.014 [0.013, 0.018] | 0.014 [0.012, 0.020] |
| Naive correlations against permuted reference, Spearman | -0.019 [-0.516, 0.497] | 0.004 [-0.471, 0.490] | -0.012 [-0.558, 0.577] |

<!-- END procan-permutations -->

Shuffling cell lines in r3 removes most of the reference covariance, as it should. The rank
correlation against a shuffled reference varies widely from one shuffle to the next, so one
shuffle tells little and small differences in Spearman should not be over-read.

## What this shows

- A diagonal correction with cross-fitted `sd` reduced the Frobenius error by a small amount in
  all three strata. Most of that is the variances (compare the off-diagonal table and the trace
  ratio). Correlations changed little: the bootstrap interval for correlation RMSE includes zero in the mid and high strata
  with the smoothed `sd`, and Spearman did not improve.
- ML and the moment correction gave nearly the same result. The factor model was no better.
- A full noise covariance, pooled from replicates, reduced the error much more, including when
  the noise and reference came from different cell lines.

## What this does not show

- That correcting is safe without good error estimates. Here they came from replicates.
- Anything about other datasets, instruments, acquisition methods or preprocessing.
- Performance when values are missing: incomplete lines and poorly observed proteins were
  removed.
- Accuracy against a true covariance. The reference is a noisy estimate from the same study.
- That you need this package when every sample has replicates. The cross-covariance of two
  replicates, used here as the reference, then estimates the latent covariance directly.
- How large the gain would be if the diagonal estimators' assumptions held. They did not: see
  the noise table. The package does not estimate a full noise covariance; you supply it as
  `error_cov`.

## Reproduce

```bash
uv run python scripts/download_procan.py
uv run --extra examples python examples/real_data/procan_analysis.py    # hours
uv run --extra examples python examples/real_data/procan_supplement.py
uv run --extra examples python examples/real_data/procan_figures.py
uv run python examples/real_data/procan_tables.py
```
