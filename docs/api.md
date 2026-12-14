# API reference

## Functional estimators

- `naive_covariance(X)`: ordinary unbiased empirical covariance.
- `corrected_covariance(X, sd, ...)`: subtract known average error covariance, optionally fit
  a covariate mean model, shrink, and repair PSD.
- `estimate_covariance(...)`: small dispatcher for the two transparent estimators.
- `covariance_to_correlation(covariance)`: normalize by latent variances.

## Models

- `HeteroscedasticGaussianCovariance`: dense marginal MLE with profiled GLS mean.
- `HeteroscedasticFactorAnalysis`: low-rank-plus-diagonal latent covariance.

Both accept `allow_missing=True` for [unmeasured entries](missing-values.md). The dense model
has `score` and `covariance_standard_errors`; the factor model has `score` and `transform`.

## Uncertainty, model choice and checks

- `bootstrap_covariance(X, sd, estimator=..., method=...)`: nonparametric or parametric
  bootstrap; see [uncertainty](uncertainty.md).
- `select_n_factors(X, sd, ranks, method="cv"|"bic")`: see [rank selection](rank-selection.md).
- `check_sd_calibration(replicates, sd)`: see [checking the error bars](calibration.md).

## Interoperability and validation

- `from_anndata`: layer-aware, subset-aware AnnData workflow.
- `residualize`: explicit OLS mean model with leverage diagnostics.
- `simulate_measurement_error`: deterministic ground-truth simulation.
- `posterior_samples_to_gaussian`: descriptive summary of posterior draws; requires
  `acknowledge_shrinkage=True`, and its output is [not valid input](single-cell.md#why-posterior-summaries-fail)
  for the noise-aware estimators.
- `relative_frobenius_error`, `spectral_norm_error`, `correlation_rmse`,
  `principal_subspace_angle`: scientific recovery metrics.

All public data matrices use observations × features. Signatures and docstrings follow,
generated from the source.

## Reference: estimators

::: noisecov.naive_covariance

::: noisecov.corrected_covariance

::: noisecov.estimate_covariance

::: noisecov.covariance_to_correlation

## Reference: model classes

::: noisecov.HeteroscedasticGaussianCovariance

::: noisecov.HeteroscedasticFactorAnalysis

## Reference: uncertainty, rank and checks

::: noisecov.bootstrap_covariance

::: noisecov.BootstrapResult

::: noisecov.select_n_factors

::: noisecov.RankSelection

::: noisecov.check_sd_calibration

::: noisecov.CalibrationResult

## Reference: anndata, preprocessing and simulation

::: noisecov.from_anndata

::: noisecov.AnnDataCovarianceResult

::: noisecov.residualize

::: noisecov.ResidualizationResult

::: noisecov.simulate_measurement_error

::: noisecov.SimulationResult

::: noisecov.make_covariance

::: noisecov.posterior_samples_to_gaussian

## Reference: metrics

::: noisecov.relative_frobenius_error

::: noisecov.spectral_norm_error

::: noisecov.correlation_rmse

::: noisecov.principal_subspace_angle
