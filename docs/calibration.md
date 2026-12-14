# Checking the error bars

Every noise-aware estimator takes `sd` on trust. If you have replicate measurements, compare
`sd` with how much the replicates actually disagree:

```python
result = nc.check_sd_calibration(replicates, sd)  # (observations, replicates, features)
result.sd_scale      # per feature: multiply sd by this to match the replicates
result.flagged       # chi-square test per feature, Bonferroni corrected
result.max_abs_noise_correlation
```

For each observation and feature it computes Cochran's Q
([Cochran, 1954](https://doi.org/10.2307/3001666)), the weighted sum of squared deviations from
the replicates' weighted mean. With independent Gaussian errors of the stated size, the sum
over observations is chi-square with `observations × (replicates − 1)` degrees of freedom.

## What it can detect

- error bars that are too small or too large overall, per feature (`sd_scale`);
- heavier tails than Gaussian (`fraction_above_1_96`, `fraction_above_3` against 0.050 and
  0.0027);
- noise that is correlated between features (`max_abs_noise_correlation`), which the diagonal
  estimators assume away.

## What it cannot detect

- **Errors shared by all replicates.** A common preparation, batch or calibration error cancels
  in the differences. If your replicates are re-injections or re-reads of one preparation, the
  check says nothing about preparation noise.
- Anything about observations that have no replicates.
- Error bars that are too large for some observations and too small for others and average out.
- It cannot separate wrong variances from non-Gaussian errors: both move the statistic.

A p-value only says the data disagree with the stated `sd`. With many observations a practically
irrelevant difference is flagged, so read `sd_scale` as well. Do not rescale `sd` and then
report a fit as if the scale had been known in advance.
