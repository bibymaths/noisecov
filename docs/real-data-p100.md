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
| Plates | 18 | 18 |
| Cell lines | 6 | 6 |

<!-- END p100-data -->

The noise estimate is one value per probe, the same for every condition. There is then nothing
for maximum likelihood to reweight, so it is left out here.

## The noise

<!-- BEGIN p100-noise -->

| Noise diagnostic | Normalised | Raw ratios |
| --- | ---: | ---: |
| Median share of a probe's variance that lies between plates | 86% | 77% |
| Median noise variance / within-plate variance | 31% | 82% |
| Probe pairs with noise correlation above 0.2 in size | 33% | 100% |
| Same, after permuting wells separately per probe | 0% | 0% |
| Mean noise correlation | 0.02 | 0.72 |
| Standardised replicate differences: sd | 1.02 | 1.03 |
| Standardised replicate differences: excess kurtosis | 11.6 | 37.9 |
| Share beyond 3 (Gaussian: 0.27%) | 1.6% | 1.7% |

<!-- END p100-noise -->

The scale of the noise estimate matches the replicate differences. Errors are correlated between
probes, almost uniformly so before normalisation, and their tails are very far from Gaussian.

## Error against the reference

Lower is better for the first three columns, higher for Spearman, and 1 is ideal for the trace
ratio. Every raw corrected matrix was indefinite, so corrected estimates are eigenvalue-clipped.

<!-- BEGIN p100-point -->

| Normalised | Rel. Frobenius | Off-diagonal only | Correlation RMSE | Spearman | Trace ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 0.609 | 0.677 | 0.170 | 0.760 | 1.494 |
| Corrected (diagonal) | 0.536 | 0.655 | 0.190 | 0.752 | 1.182 |
| Corrected (full noise covariance) | 0.399 | 0.484 | 0.154 | 0.818 | 1.140 |
| Factor (diagonal) | 0.498 | 0.611 | 0.193 | 0.754 | 1.068 |

| Raw ratios | Rel. Frobenius | Off-diagonal only | Correlation RMSE | Spearman | Trace ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 1.572 | 1.801 | 0.341 | 0.618 | 1.955 |
| Corrected (diagonal) | 1.487 | 1.747 | 0.527 | 0.508 | 1.317 |
| Corrected (full noise covariance) | 0.498 | 0.568 | 0.253 | 0.681 | 1.008 |
| Factor (diagonal) | 1.354 | 1.590 | 0.535 | 0.510 | 1.209 |

<!-- END p100-point -->

All errors are large: within plates the noise is substantial and the reference is itself noisy.

### Differences from naive

Bootstrap, 200 resamples of conditions drawn within each plate and half, with the noise model
refitted each time. Median and 95% interval of the paired difference.

<!-- BEGIN p100-bootstrap -->

| Normalised: minus naive | Rel. Frobenius | Correlation RMSE | Spearman |
| --- | ---: | ---: | ---: |
| Corrected (diagonal) | -0.068 [-0.098, -0.047] | +0.019 [+0.007, +0.032] | -0.008 [-0.014, -0.003] |
| Corrected (full noise covariance) | -0.174 [-0.252, -0.109] | -0.010 [-0.025, +0.003] | +0.040 [+0.015, +0.069] |
| Factor (diagonal) | -0.104 [-0.142, -0.075] | +0.020 [+0.006, +0.034] | -0.004 [-0.009, -0.001] |

| Raw ratios: minus naive | Rel. Frobenius | Correlation RMSE | Spearman |
| --- | ---: | ---: | ---: |
| Corrected (diagonal) | -0.082 [-0.138, -0.048] | +0.157 [+0.114, +0.203] | -0.086 [-0.157, -0.029] |
| Corrected (full noise covariance) | -0.910 [-1.655, -0.429] | -0.047 [-0.195, +0.096] | +0.019 [-0.090, +0.135] |
| Factor (diagonal) | -0.208 [-0.292, -0.148] | +0.162 [+0.121, +0.204] | -0.083 [-0.145, -0.031] |

<!-- END p100-bootstrap -->

## Checks

### Other choices of wells and halves

<!-- BEGIN p100-sensitivity -->

| Estimator (normalised) | Seed 0: Frobenius / corr. RMSE | Seed 1: Frobenius / corr. RMSE | Seed 2: Frobenius / corr. RMSE |
| --- | ---: | ---: | ---: |
| Naive | 0.609 / 0.170 | 0.511 / 0.155 | 0.512 / 0.161 |
| Corrected (diagonal) | 0.536 / 0.190 | 0.439 / 0.172 | 0.430 / 0.173 |
| Corrected (full noise covariance) | 0.399 / 0.154 | 0.340 / 0.140 | 0.306 / 0.131 |
| Factor (diagonal) | 0.498 / 0.193 | 0.416 / 0.174 | 0.411 / 0.175 |

<!-- END p100-sensitivity -->

The order of the estimators is the same in all three draws, on both measures.

### Wrong scale of `sd`

<!-- BEGIN p100-scaled -->

| Estimator (normalised) | sd 0.5x: Frobenius / corr. RMSE | sd 1x: Frobenius / corr. RMSE | sd 2x: Frobenius / corr. RMSE |
| --- | ---: | ---: | ---: |
| Naive | 0.609 / 0.170 | 0.609 / 0.170 | 0.609 / 0.170 |
| Corrected (diagonal) | 0.585 / 0.174 | 0.536 / 0.190 | 0.480 / 0.249 |
| Corrected (full noise covariance) | 0.542 / 0.165 | 0.399 / 0.154 | 0.349 / 0.194 |
| Factor (diagonal) | 0.534 / 0.175 | 0.498 / 0.193 | 0.482 / 0.244 |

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

- Subtracting only the per-probe noise variance can hurt. It enlarges every correlation,
  including those that come from noise, and here correlation RMSE got worse, with an interval that excludes
  zero. On the raw ratios it got much worse.
- A full noise covariance estimated from other conditions lowered the Frobenius error. Its
  correlation RMSE was not clearly different from naive: the interval includes zero.
- The factor model, also with a diagonal `sd`, shared the diagonal correction's problem.
- Normalisation removed much of the correlated noise, but not all of it.

## What this does not show

- Anything about variation between plates or between cell lines, which was removed.
- Accuracy against a true covariance. The reference is a noisy estimate from the same study.
- Noise from sources that replicate wells on one plate share.
- Anything about other assays. Normalisation can itself induce correlation between probes.
- That correcting is safe without replicates to build the noise model from.

## Reproduce

```bash
uv run python scripts/download_lincs_p100.py
uv run --extra examples python examples/real_data/p100_analysis.py   # about 15 minutes
uv run python examples/real_data/p100_tables.py
```
