# Real data: phosphoproteomics (LINCS P100)

A second test on replicate data: the LINCS P100 assay, about 96 phosphopeptides measured after
3 hours of treatment with about 90 compounds in six cell lines
([Litichevskiy et al., 2018](https://doi.org/10.1016/j.cels.2018.03.012);
[GEO GSE101406](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE101406)). The series
record states no licence, so this repository holds only the scripts and summary statistics.

**In short:** a full noise covariance reduced the Frobenius error. A diagonal correction lowered the
Frobenius error but made the correlations **worse** than doing nothing.

## Design

A condition is one compound, dose and cell line on one plate, with three replicate wells, taken
in random order:

- **r1** is the data the estimators see;
- **r2 and r3** give the noise model and the reference `Cov(r2, r3)`.

Conditions are split in two halves on every plate. The noise model for one half comes from the
r2 − r3 differences of the other; estimate and reference come from the half itself. Numbers are
the average of the two directions ([why the halves matter](real-data.md#design)).

!!! warning "Within-plate variation only"
    Replicate wells of a condition sit on the same plate, so a plate effect is shared by r1, r2
    and r3 and would pass as signal. **Plate means are therefore removed** from the estimate and
    the reference alike. Each cell line has its own plates, so differences between cell lines
    are removed too. What is estimated is how probes co-vary across compounds within a plate.

!!! warning "Replicates are neighbouring wells"
    The three wells of a condition sit side by side in one row. Anything that depends on where
    a well is on the plate is therefore shared by r1, r2 and r3 as well, and counts as signal.
    Removing plate means does not remove it. A [stricter analysis](#position-on-the-plate) is
    given below, but position and compound cannot be fully separated with this layout.

Two versions of the data are analysed: the **normalised** values (GEO level 3) and the **raw
ratios** (level 2). Probes observed in at least 98% of triples were kept, then conditions with
any missing value were dropped.

<!-- BEGIN p100-data -->

| Data | Normalised | Raw ratios |
| --- | ---: | ---: |
| Wells | 1684 | 1713 |
| Probes used (of 96) | 51 | 47 |
| Conditions used | 486 | 508 |
| Conditions with three replicate wells | 541 | 564 |
| Of these, replicates in adjacent columns of one row | 541 | 564 |
| Plates | 18 | 18 |
| Cell lines | 6 | 6 |

<!-- END p100-data -->

The noise estimate is one value per probe, the same for every condition. Maximum likelihood
was not run: with such noise it differs from the estimator here only in how an indefinite
matrix is repaired (in noise-whitened rather than ordinary coordinates). Every raw matrix here
was indefinite, so it can give different numbers, especially with the full noise covariance.

## The noise

<!-- BEGIN p100-noise -->

| Noise diagnostic | Normalised | Raw ratios |
| --- | ---: | ---: |
| Median share of a probe's variance that lies between plates | 86% | 77% |
| Median noise variance / within-plate variance | 31% | 82% |
| Probe pairs with noise correlation above 0.2 in size | 33% | 100% |
| Same, after permuting wells separately per probe | 0% | 0% |
| Probes whose noise estimate is at least their within-plate variance | 0% | 27% |
| Mean noise correlation | 0.02 | 0.72 |
| Standardised replicate differences: sd | 1.02 | 1.03 |
| Standardised replicate differences: excess kurtosis | 11.6 | 37.9 |
| Share beyond 3 (Gaussian: 0.27%) | 1.6% | 1.7% |

<!-- END p100-noise -->

The scale of the noise estimate matches the replicate differences. Errors are correlated between
probes, almost uniformly so before normalisation, and their tails are very far from Gaussian.
On the raw ratios the estimated noise variance is as large as the whole within-plate variance
for about a quarter of the probes; the diagonal correction then leaves those with none.

![Noise correlation, standardised differences and noise variance per probe](images/p100/assumptions.png)

The middle row shows values between −6 and 6 only. The bottom row uses all conditions: probes
near or above the line have noise variance as large as their whole within-plate variance.

## Error against the reference

Lower is better for the first three columns, higher for Spearman, and 1 is ideal for the trace
ratio. Every raw corrected matrix was indefinite, so corrected estimates are eigenvalue-clipped.

<!-- BEGIN p100-point -->

| Normalised | Rel. Frobenius | Off-diagonal only | Correlation RMSE | Spearman | Trace ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 0.609 | 0.677 | 0.170 | 0.760 | 1.494 |
| Corrected (diagonal) | 0.536 | 0.655 | 0.190 | 0.752 | 1.182 |
| Corrected (full noise covariance) | 0.399 | 0.484 | 0.154 | 0.818 | 1.140 |
| Factor (diagonal) | 0.541 | 0.657 | 0.187 | 0.756 | 1.193 |

| Raw ratios | Rel. Frobenius | Off-diagonal only | Correlation RMSE | Spearman | Trace ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 1.572 | 1.801 | 0.341 | 0.618 | 1.955 |
| Corrected (diagonal) | 1.487 | 1.747 | 0.527 | 0.508 | 1.317 |
| Corrected (full noise covariance) | 0.498 | 0.568 | 0.253 | 0.681 | 1.008 |
| Factor (diagonal) | 1.485 | 1.743 | 0.525 | 0.516 | 1.326 |

<!-- END p100-point -->

All errors are large: within plates the noise is substantial and the reference is itself noisy.
The factor model's rank was chosen by held-out likelihood, and it took the largest rank tried
(35, not far below the number of probes). These data do not point to a low-rank structure, and
the fit behaves much like the diagonal correction.

### Differences from naive

Bootstrap, 200 resamples of conditions drawn within each plate and half, with the noise model
refitted each time. Within each plate and half the resampled deviations are widened by
`sqrt(n / (n - 1))`, because resampling a small group shrinks its covariance. The medians are
still smaller in size than several point differences, most for the full noise covariance, so
read the intervals as a guide to variability rather than as centred on the point values.

<!-- BEGIN p100-bootstrap -->

| Normalised: minus naive | Metric | Point | Bootstrap median | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Corrected (diagonal) | Rel. Frobenius | -0.073 | -0.065 | [-0.093, -0.045] |
| Corrected (diagonal) | Correlation RMSE | +0.020 | +0.017 | [+0.006, +0.029] |
| Corrected (diagonal) | Spearman | -0.008 | -0.008 | [-0.013, -0.003] |
| Corrected (full noise covariance) | Rel. Frobenius | -0.209 | -0.166 | [-0.243, -0.104] |
| Corrected (full noise covariance) | Correlation RMSE | -0.016 | -0.010 | [-0.023, +0.002] |
| Corrected (full noise covariance) | Spearman | +0.058 | +0.038 | [+0.015, +0.067] |
| Factor (diagonal) | Rel. Frobenius | -0.067 | -0.058 | [-0.081, -0.041] |
| Factor (diagonal) | Correlation RMSE | +0.017 | +0.014 | [+0.003, +0.026] |
| Factor (diagonal) | Spearman | -0.004 | -0.003 | [-0.006, +0.000] |

| Raw ratios: minus naive | Metric | Point | Bootstrap median | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Corrected (diagonal) | Rel. Frobenius | -0.084 | -0.078 | [-0.131, -0.046] |
| Corrected (diagonal) | Correlation RMSE | +0.186 | +0.148 | [+0.107, +0.194] |
| Corrected (diagonal) | Spearman | -0.111 | -0.080 | [-0.156, -0.026] |
| Corrected (full noise covariance) | Rel. Frobenius | -1.074 | -0.910 | [-1.644, -0.438] |
| Corrected (full noise covariance) | Correlation RMSE | -0.088 | -0.051 | [-0.199, +0.088] |
| Corrected (full noise covariance) | Spearman | +0.063 | +0.023 | [-0.077, +0.137] |
| Factor (diagonal) | Rel. Frobenius | -0.087 | -0.079 | [-0.136, -0.046] |
| Factor (diagonal) | Correlation RMSE | +0.184 | +0.146 | [+0.108, +0.187] |
| Factor (diagonal) | Spearman | -0.102 | -0.073 | [-0.137, -0.029] |

<!-- END p100-bootstrap -->

![Paired differences from the naive estimator, with point estimates](images/p100/paired_differences.png)

## Checks

### Position on the plate

Here plate-by-column-block means (columns 1–3, 4–6, 7–9, 10–12) are removed instead of plate
means. This takes out position effects along a row, together with any real signal that follows
the plate layout, and leaves only a few conditions per group, so it is noisy, the raw ratios
especially.

<!-- BEGIN p100-blocks -->

| Normalised | Rel. Frobenius | Off-diagonal only | Correlation RMSE | Spearman | Trace ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 0.683 | 0.734 | 0.209 | 0.737 | 1.597 |
| Corrected (diagonal) | 0.606 | 0.708 | 0.223 | 0.730 | 1.245 |
| Corrected (full noise covariance) | 0.455 | 0.527 | 0.186 | 0.801 | 1.190 |
| Factor (diagonal) | 0.613 | 0.712 | 0.220 | 0.734 | 1.259 |

| Raw ratios | Rel. Frobenius | Off-diagonal only | Correlation RMSE | Spearman | Trace ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 1.868 | 2.057 | 0.748 | 0.446 | 2.404 |
| Corrected (diagonal) | 1.776 | 1.995 | 0.893 | 0.334 | 1.633 |
| Corrected (full noise covariance) | 0.620 | 0.677 | 0.577 | 0.589 | 1.174 |
| Factor (diagonal) | 1.772 | 1.991 | 0.894 | 0.331 | 1.643 |

<!-- END p100-blocks -->

All errors are higher. The full noise covariance still has the lowest, and the diagonal
correction still lowers the Frobenius error while raising correlation RMSE.

### Other choices of wells and halves

<!-- BEGIN p100-sensitivity -->

| Estimator (normalised) | Seed 0: Frobenius / corr. RMSE | Seed 1: Frobenius / corr. RMSE | Seed 2: Frobenius / corr. RMSE |
| --- | ---: | ---: | ---: |
| Naive | 0.609 / 0.170 | 0.511 / 0.155 | 0.512 / 0.161 |
| Corrected (diagonal) | 0.536 / 0.190 | 0.439 / 0.172 | 0.430 / 0.173 |
| Corrected (full noise covariance) | 0.399 / 0.154 | 0.340 / 0.140 | 0.306 / 0.131 |
| Factor (diagonal) | 0.541 / 0.187 | 0.444 / 0.169 | 0.435 / 0.170 |

<!-- END p100-sensitivity -->

The order of the estimators is the same in all three draws, on both measures.

### Wrong scale of `sd`

<!-- BEGIN p100-scaled -->

| Estimator (normalised) | sd 0.5x: Frobenius / corr. RMSE | sd 1x: Frobenius / corr. RMSE | sd 2x: Frobenius / corr. RMSE |
| --- | ---: | ---: | ---: |
| Naive | 0.609 / 0.170 | 0.609 / 0.170 | 0.609 / 0.170 |
| Corrected (diagonal) | 0.585 / 0.174 | 0.536 / 0.190 | 0.480 / 0.249 |
| Corrected (full noise covariance) | 0.542 / 0.165 | 0.399 / 0.154 | 0.349 / 0.194 |
| Factor (diagonal) | 0.586 / 0.174 | 0.541 / 0.187 | 0.493 / 0.239 |

<!-- END p100-scaled -->

Doubling the noise estimate **lowers** the Frobenius error of the diagonal correction while
making its correlations much worse. On these data a lower Frobenius error alone is not evidence
of a better estimate.

### Is there signal to recover?

<!-- BEGIN p100-permutations -->

| Off-diagonal RMS covariance | Normalised | Raw ratios |
| --- | ---: | ---: |
| Reference | 0.023 | 0.041 |
| Permuted reference, median [2.5%, 97.5%] | 0.005 [0.004, 0.006] | 0.010 [0.007, 0.020] |

<!-- END p100-permutations -->

Pairing r2 with a randomly chosen r3 from the same plate removes most of the reference
covariance, so the reference does carry structure shared between replicates.

## What this shows

- Subtracting only the per-probe noise variance can hurt. Removing variance from the diagonal
  tends to enlarge correlations, including those that come from noise, and here correlation
  RMSE got worse, with an interval that excludes zero. On the raw ratios it got much worse.
- A full noise covariance estimated from other conditions lowered the Frobenius error. Its
  correlation RMSE was not clearly different from naive: the interval includes zero.
- The factor model, also with a diagonal `sd`, was no better than the diagonal correction.
- Normalisation removed much of the correlated noise, but not all of it.

## What this does not show

- Anything about variation between plates or between cell lines, which was removed.
- Accuracy against a true covariance. The reference is a noisy estimate from the same study.
- Effects of well position or anything else that neighbouring wells on a plate share.
- Anything about other assays. Normalisation can itself induce correlation between probes.
- That correcting is safe without replicates to build the noise model from.

## Reproduce

```bash
uv run python scripts/download_lincs_p100.py
uv run --extra examples python examples/real_data/p100_analysis.py   # about 30 minutes
uv run --extra examples python examples/real_data/p100_figures.py
uv run python examples/real_data/p100_tables.py
```
