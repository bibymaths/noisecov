# Changelog

The version numbers follow `pyproject.toml`.

## Unreleased

- Evaluation on LINCS P100 replicate data: a diagonal correction can make correlations worse
  when noise is correlated between features.

## 0.1.0 (2026-12-14)

First release.

- Naive, noise-corrected, maximum likelihood and heteroscedastic factor estimators of a latent
  covariance, with AnnData support and a command line interface.
- Bootstrap and observed-information uncertainty, factor rank selection, missing values and a
  check of `sd` against replicates.
- `posterior_samples_to_gaussian` requires `acknowledge_shrinkage=True`: its output must not
  be fed to the noise-aware estimators.
- Task snippets, `llms.txt`, `llms-full.txt` and `api.json` for AI tools.
- The package takes `sd` or `error_cov` as known; it does not estimate them. Noise that is
  correlated between features has to be supplied as `error_cov`.
