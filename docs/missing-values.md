# Missing values

By default, NaN anywhere is an error. The maximum likelihood and factor estimators accept
unmeasured entries of `X` on request:

```python
model = nc.HeteroscedasticGaussianCovariance(allow_missing=True).fit(X, sd)
factor = nc.HeteroscedasticFactorAnalysis(5, allow_missing=True).fit(X, sd)
```

Each observation then contributes the Gaussian density of the features it has:

$$
x_{c,O_c} \sim \mathcal N\big(\mu_{O_c},\; (\Sigma + D_c)_{O_c O_c}\big).
$$

`sd` (or `error_cov`) entries for unmeasured values are ignored and may be NaN. `score`,
`transform` and `covariance_standard_errors` accept the same pattern. Nothing is imputed.

## Limits

- Ignoring the reason a value is missing is justified only when data are **missing at random**
  ([Rubin, 1976](https://doi.org/10.1093/biomet/63.3.581)). If low values go unmeasured more
  often, as in much mass-spectrometry data, estimates are biased, and nothing here detects it.
- With covariates, every mean coefficient must be estimable from each feature's measured
  rows (for example, a feature measured in only one of two groups is rejected). The dense
  `score` and `covariance_standard_errors` re-estimate the mean, so the same applies to the
  data passed to them.
- Every feature must be measured in at least two observations. Two features never measured
  together have no information about their covariance; the fit does not warn about this.
- `corrected_covariance`, `naive_covariance`, `from_anndata`, `bootstrap_covariance` and
  `select_n_factors` do not accept missing values.

The tests check the likelihood against an explicit sum of per-observation marginal densities,
and that complete data give the same fit with or without the option.
