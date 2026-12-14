# Changelog

The version numbers follow `pyproject.toml`.

## 0.1.0 (unreleased)

First release.

- Naive, noise-corrected, maximum likelihood and heteroscedastic factor estimators of a latent
  covariance, with AnnData support and a command line interface.
- Bootstrap and observed-information uncertainty, factor rank selection, missing values and a
  check of `sd` against replicates.
- `posterior_samples_to_gaussian` requires `acknowledge_shrinkage=True`: its output must not
  be fed to the noise-aware estimators.
