# Real data: replicate proteomics

A test of the estimators on the ProCan-DepMapSanger proteomics replicates
([Gonçalves et al., 2022](https://doi.org/10.1016/j.ccell.2022.06.010);
[data record](https://doi.org/10.6084/m9.figshare.19345397)). The figshare record states no
licence, so this repository holds only the scripts and summary statistics. See
`data/README.md`.

A second dataset, with a harsher result for the diagonal correction, is on the
[phosphoproteomics page](real-data-p100.md).

**In short:** correcting with a per-protein (diagonal) `sd` helped a little. The replicate
noise is correlated between proteins, and subtracting a full noise covariance helped much more.

## Design

For each cell line with three or more peptide preparations, one run was taken from each of
three preparations, in random order:

- **r1** is the data the estimators see;
- **r2 and r3** give the noise model and the reference `Cov(r2, r3)`.

The cell lines are split in two halves. **The noise model for one half is built from the
r2 − r3 differences of the other half**, and the estimate and reference come from the half
itself. Every number below is the average of the two directions.

!!! warning "Why the halves matter"
    With noise and reference taken from the same lines, the noise subtracted from r1 and the
    noise already absent from the reference are the same quantity and cancel. The error then
    mostly measures how close the covariance of r1 is to that of r2 and r3, whatever the
    correction does. An earlier version of this analysis did this and reported full-covariance
    errors far lower than those below.

Noise that is independent between preparations cancels in the reference. The reference is
still an estimate from a finite sample, not the truth. Anything that two or three of the
preparations share counts as signal, including a shared instrument (see below).

Proteins observed in at least 98% of the triples were split by mean intensity into thirds, and
100 were drawn from each. **Low, mid and high are thirds of these mostly-observed proteins, not
of the proteome:** dividing all proteins that way was not possible without imputation. Within
a stratum, cell lines with any missing value were dropped, which is unlikely to be random.

<!-- BEGIN procan-data -->

| Stratum | Proteins | Cell lines used | Cell lines dropped | Mean log2 intensity | Factor rank chosen (each half) |
| --- | ---: | ---: | ---: | ---: | ---: |
| low | 100 | 638 | 291 | 5.16 | 20 / 10 |
| mid | 100 | 744 | 185 | 6.29 | 20 / 20 |
| high | 100 | 881 | 48 | 7.94 | 30 / 30 |

695 of the 929 cell lines with three preparations have their three runs on three different instruments.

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
| Naive | 0.284 | 0.245 | 0.192 |
| Corrected (diagonal) | 0.266 | 0.233 | 0.184 |
| Corrected, unsmoothed sd | 0.262 | 0.227 | 0.181 |
| Corrected, per-measurement sd | 0.266 | 0.233 | 0.184 |
| ML (diagonal) | 0.264 | 0.232 | 0.183 |
| Factor (diagonal) | 0.272 | 0.237 | 0.184 |
| Corrected (full noise covariance) | 0.191 | 0.143 | 0.102 |
| ML (full noise covariance) | 0.190 | 0.146 | 0.103 |

| Relative Frobenius error, off-diagonal only | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.281 | 0.247 | 0.191 |
| Corrected (diagonal) | 0.277 | 0.244 | 0.189 |
| Corrected, unsmoothed sd | 0.275 | 0.241 | 0.188 |
| Corrected, per-measurement sd | 0.277 | 0.244 | 0.189 |
| ML (diagonal) | 0.275 | 0.243 | 0.189 |
| Factor (diagonal) | 0.284 | 0.249 | 0.189 |
| Corrected (full noise covariance) | 0.200 | 0.151 | 0.105 |
| ML (full noise covariance) | 0.199 | 0.153 | 0.106 |

| Correlation RMSE | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.095 | 0.092 | 0.094 |
| Corrected (diagonal) | 0.089 | 0.090 | 0.091 |
| Corrected, unsmoothed sd | 0.088 | 0.087 | 0.087 |
| Corrected, per-measurement sd | 0.089 | 0.090 | 0.091 |
| ML (diagonal) | 0.089 | 0.090 | 0.091 |
| Factor (diagonal) | 0.102 | 0.097 | 0.094 |
| Corrected (full noise covariance) | 0.071 | 0.058 | 0.051 |
| ML (full noise covariance) | 0.068 | 0.058 | 0.050 |

| Off-diagonal Spearman | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.962 | 0.959 | 0.967 |
| Corrected (diagonal) | 0.961 | 0.959 | 0.966 |
| Corrected, unsmoothed sd | 0.961 | 0.959 | 0.967 |
| Corrected, per-measurement sd | 0.961 | 0.959 | 0.966 |
| ML (diagonal) | 0.961 | 0.959 | 0.966 |
| Factor (diagonal) | 0.957 | 0.957 | 0.965 |
| Corrected (full noise covariance) | 0.974 | 0.981 | 0.987 |
| ML (full noise covariance) | 0.976 | 0.981 | 0.987 |

| Trace / reference trace | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 1.311 | 1.245 | 1.214 |
| Corrected (diagonal) | 1.065 | 1.064 | 1.060 |
| Corrected, unsmoothed sd | 1.058 | 1.071 | 1.064 |
| Corrected, per-measurement sd | 1.065 | 1.056 | 1.062 |
| ML (diagonal) | 1.061 | 1.061 | 1.058 |
| Factor (diagonal) | 1.026 | 1.043 | 1.048 |
| Corrected (full noise covariance) | 1.031 | 1.037 | 1.025 |
| ML (full noise covariance) | 1.049 | 1.052 | 1.041 |

<!-- END procan-point -->

### Differences from naive

Bootstrap, 200 resamples of cell lines drawn within each half, with the noise model refitted
on every resample. Median and 95% interval of the paired difference. Several medians, most for
the full noise covariance, are smaller in size than the differences between the point
estimates above; resampling adds sampling noise to both estimate and reference, which probably
compresses differences between errors. Read the intervals as a guide to variability, not as
intervals centred on those differences. Negative is better for
the first two, positive for Spearman. ML with the full noise covariance was not bootstrapped.

<!-- BEGIN procan-bootstrap -->

| Relative Frobenius error minus naive | low | mid | high |
| --- | ---: | ---: | ---: |
| Corrected (diagonal) | -0.017 [-0.019, -0.015] | -0.011 [-0.013, -0.010] | -0.007 [-0.008, -0.006] |
| Corrected, unsmoothed sd | -0.020 [-0.023, -0.018] | -0.016 [-0.018, -0.014] | -0.010 [-0.011, -0.008] |
| Corrected, per-measurement sd | -0.017 [-0.019, -0.015] | -0.011 [-0.013, -0.010] | -0.007 [-0.008, -0.006] |
| ML (diagonal) | -0.019 [-0.021, -0.016] | -0.012 [-0.014, -0.011] | -0.008 [-0.009, -0.007] |
| Factor (diagonal) | -0.011 [-0.014, -0.008] | -0.007 [-0.009, -0.005] | -0.007 [-0.008, -0.006] |
| Corrected (full noise covariance) | -0.074 [-0.096, -0.054] | -0.081 [-0.109, -0.056] | -0.075 [-0.093, -0.050] |

| Correlation RMSE minus naive | low | mid | high |
| --- | ---: | ---: | ---: |
| Corrected (diagonal) | -0.005 [-0.009, -0.002] | -0.003 [-0.005, +0.000] | -0.003 [-0.006, +0.000] |
| Corrected, unsmoothed sd | -0.006 [-0.010, -0.002] | -0.004 [-0.007, -0.001] | -0.006 [-0.009, -0.003] |
| Corrected, per-measurement sd | -0.005 [-0.009, -0.002] | -0.002 [-0.005, +0.001] | -0.003 [-0.006, +0.000] |
| ML (diagonal) | -0.005 [-0.009, -0.001] | -0.003 [-0.005, +0.000] | -0.003 [-0.006, +0.000] |
| Factor (diagonal) | +0.008 [+0.002, +0.014] | +0.005 [+0.002, +0.009] | +0.000 [-0.003, +0.004] |
| Corrected (full noise covariance) | -0.016 [-0.023, -0.011] | -0.024 [-0.031, -0.014] | -0.034 [-0.041, -0.023] |

| Off-diagonal Spearman minus naive | low | mid | high |
| --- | ---: | ---: | ---: |
| Corrected (diagonal) | +0.000 [-0.001, +0.001] | +0.000 [-0.000, +0.001] | -0.001 [-0.001, -0.000] |
| Corrected, unsmoothed sd | +0.000 [-0.001, +0.001] | +0.000 [-0.000, +0.001] | -0.000 [-0.001, +0.000] |
| Corrected, per-measurement sd | +0.000 [-0.001, +0.001] | +0.000 [-0.000, +0.001] | -0.001 [-0.001, -0.000] |
| ML (diagonal) | +0.000 [-0.001, +0.001] | +0.000 [-0.000, +0.001] | -0.001 [-0.001, -0.000] |
| Factor (diagonal) | -0.004 [-0.006, -0.003] | -0.002 [-0.003, -0.001] | -0.001 [-0.002, -0.001] |
| Corrected (full noise covariance) | +0.010 [+0.004, +0.018] | +0.018 [+0.009, +0.028] | +0.018 [+0.011, +0.026] |

<!-- END procan-bootstrap -->

![Paired differences from the naive estimator](images/procan/paired_differences.png)

## Checks

The disjoint halves replaced the original design after a review. The instrument restriction,
the ranks above 30 and the repeated permutations were also added after seeing results.

### Runs on three different instruments

r2 and r3 can come from the same instrument, whose effect then counts as signal in the
reference, and r1 can share an instrument with either. Here the evaluation is restricted to
cell lines whose three runs come from three different instruments. Fewer lines are used, so
the errors are not comparable in size with the tables above; compare the estimators within
this table. Their order is the same as above: the full noise covariance has lower Frobenius
error and correlation RMSE than the diagonal correction, which is lower than naive.

<!-- BEGIN procan-instruments -->

| Stratum | low | mid | high |
| --- | ---: | ---: | ---: |
| Cell lines used | 462 | 553 | 655 |

| Relative Frobenius error | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.355 | 0.303 | 0.237 |
| Corrected (diagonal) | 0.334 | 0.290 | 0.228 |
| Corrected, unsmoothed sd | 0.330 | 0.284 | 0.225 |
| Corrected, per-measurement sd | 0.335 | 0.290 | 0.228 |
| ML (diagonal) | 0.332 | 0.288 | 0.227 |
| Factor (diagonal) | 0.339 | 0.293 | 0.228 |
| Corrected (full noise covariance) | 0.243 | 0.183 | 0.141 |

| Correlation RMSE | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.113 | 0.112 | 0.108 |
| Corrected (diagonal) | 0.108 | 0.109 | 0.105 |
| Corrected, unsmoothed sd | 0.107 | 0.107 | 0.102 |
| Corrected, per-measurement sd | 0.108 | 0.110 | 0.105 |
| ML (diagonal) | 0.108 | 0.109 | 0.105 |
| Factor (diagonal) | 0.120 | 0.116 | 0.108 |
| Corrected (full noise covariance) | 0.086 | 0.076 | 0.065 |

| Off-diagonal Spearman | low | mid | high |
| --- | ---: | ---: | ---: |
| Naive | 0.944 | 0.939 | 0.954 |
| Corrected (diagonal) | 0.944 | 0.939 | 0.953 |
| Corrected, unsmoothed sd | 0.944 | 0.940 | 0.954 |
| Corrected, per-measurement sd | 0.944 | 0.939 | 0.953 |
| ML (diagonal) | 0.944 | 0.939 | 0.953 |
| Factor (diagonal) | 0.939 | 0.937 | 0.953 |
| Corrected (full noise covariance) | 0.962 | 0.969 | 0.979 |

<!-- END procan-instruments -->

### Other draws of proteins and replicates

Two more random draws of proteins and replicate runs give different error sizes and the same
order of Frobenius error: naive, diagonal, full noise covariance.

<!-- BEGIN procan-sensitivity -->

| Relative Frobenius error | low, seed 0 | low, seed 1 | low, seed 2 | mid, seed 0 | mid, seed 1 | mid, seed 2 | high, seed 0 | high, seed 1 | high, seed 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive | 0.284 | 0.224 | 0.311 | 0.245 | 0.218 | 0.211 | 0.192 | 0.159 | 0.197 |
| Corrected (diagonal) | 0.266 | 0.207 | 0.291 | 0.233 | 0.209 | 0.202 | 0.184 | 0.152 | 0.191 |
| Corrected (full noise covariance) | 0.191 | 0.168 | 0.198 | 0.143 | 0.133 | 0.123 | 0.102 | 0.095 | 0.105 |

<!-- END procan-sensitivity -->

### Wrong scale of `sd`

The noise estimates were halved or doubled.

<!-- BEGIN procan-scaled -->

| sd used | Estimator | low: Frobenius / corr. RMSE | mid: Frobenius / corr. RMSE | high: Frobenius / corr. RMSE |
| --- | ---: | ---: | ---: | ---: |
| 0.5x | Naive | 0.284 / 0.095 | 0.245 / 0.092 | 0.192 / 0.094 |
| 0.5x | Corrected (diagonal) | 0.278 / 0.088 | 0.241 / 0.087 | 0.189 / 0.088 |
| 0.5x | Corrected (full noise covariance) | 0.247 / 0.085 | 0.208 / 0.081 | 0.160 / 0.080 |
| 1x | Naive | 0.284 / 0.095 | 0.245 / 0.092 | 0.192 / 0.094 |
| 1x | Corrected (diagonal) | 0.266 / 0.089 | 0.233 / 0.090 | 0.184 / 0.091 |
| 1x | Corrected (full noise covariance) | 0.191 / 0.071 | 0.143 / 0.058 | 0.102 / 0.051 |
| 2x | Naive | 0.284 / 0.095 | 0.245 / 0.092 | 0.192 / 0.094 |
| 2x | Corrected (diagonal) | 0.264 / 0.171 | 0.231 / 0.160 | 0.180 / 0.144 |
| 2x | Corrected (full noise covariance) | 0.321 / 0.157 | 0.230 / 0.136 | 0.220 / 0.152 |

<!-- END procan-scaled -->

Doubling `sd` made the correlation RMSE of the corrected estimators much worse than doing
nothing. For the diagonal correction the Frobenius error did not show this. With `sd` halved,
the corrected estimators still beat naive, but the full noise covariance lost much of its gain.

### Number of factors

Held-out likelihood on all cell lines:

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

The primary analysis chose the rank on each half from a grid up to 30, and picked its largest
or second largest value. Beyond 30 the likelihood changed little. These data do not identify a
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
correlation of the naive estimate with a shuffled reference varies widely from one shuffle to
the next, so a single shuffle is not a useful control for Spearman.

## What this shows

- A diagonal correction with `sd` from other cell lines reduced the Frobenius error by a
  small amount in all three strata, mostly through the variances (compare the off-diagonal
  table and the trace ratio).
- It changed correlations little. With the smoothed `sd`, the bootstrap interval for
  correlation RMSE excludes zero only in the low stratum, and Spearman did not improve. The
  unsmoothed, per-protein `sd` did somewhat better on correlation RMSE.
- ML with a diagonal `sd` gave nearly the same result as the moment correction. The factor
  model was worse than naive on correlation RMSE in the low and mid strata.
- A full noise covariance, pooled from the replicates of other cell lines, reduced the error
  much more.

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
