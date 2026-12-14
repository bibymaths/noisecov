<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bibymaths/noisecov/main/docs/assets/brand/wordmark-dark.svg">
    <img alt="noisecov: covariance with known measurement error" src="https://raw.githubusercontent.com/bibymaths/noisecov/main/docs/assets/brand/wordmark-light.svg" width="520">
  </picture>
</p>

<p align="center">
  <a href="https://pypi.org/project/noisecov/"><img alt="PyPI" src="https://img.shields.io/pypi/v/noisecov"></a>
  <a href="https://doi.org/10.5281/zenodo.25186266"><img alt="DOI" src="https://zenodo.org/badge/DOI/10.5281/zenodo.25186266.svg"></a>
  <a href="https://github.com/bibymaths/noisecov/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/bibymaths/noisecov/actions/workflows/ci.yml/badge.svg"></a>
  <a href="https://bibymaths.github.io/noisecov/"><img alt="Documentation" src="https://img.shields.io/badge/docs-bibymaths.github.io%2Fnoisecov-1f2a44"></a>
  <img alt="Python 3.11 to 3.13" src="https://img.shields.io/badge/python-3.11%E2%80%933.13-3a8fd6">
  <a href="https://github.com/bibymaths/noisecov/blob/main/LICENSE"><img alt="License: BSD-3-Clause" src="https://img.shields.io/badge/license-BSD--3--Clause-c4692f"></a>
</p>

# noisecov

Ordinary covariance treats all observed variation as real variation. When every
observation × feature measurement has a known uncertainty, that mixes measurement noise with
latent variation. `noisecov` estimates covariance after accounting for that uncertainty.

For observation $c$, the model is

$$
z_c \sim \mathcal N(\mu, \Sigma), \qquad
x_c \mid z_c \sim \mathcal N(z_c, D_c),
$$

so $x_c \sim \mathcal N(\mu, \Sigma + D_c)$. The target is the latent covariance
$\Sigma$, not the covariance of the noisy observations. The common case is
$D_c=\operatorname{diag}(\delta_{c1}^2,\ldots,\delta_{cG}^2)$.

## Install

```bash
pip install noisecov      # or: uv add noisecov
```

AnnData support is optional:

```bash
pip install "noisecov[anndata]"
```

## Minimal example

```python
import noisecov as nc

data = nc.simulate_measurement_error(random_state=7)
cov = nc.corrected_covariance(data.X, data.sd, psd="clip")
corr = nc.covariance_to_correlation(cov)

model = nc.HeteroscedasticGaussianCovariance(max_iter=100)
model.fit(data.X, data.sd)
print(model.covariance_, model.converged_)
```

The corrected sample estimator is transparent:

$$
\widehat\Sigma_{\mathrm{corrected}}
= S_X - \frac{1}{C}\sum_c D_c.
$$

It can be indefinite in finite samples. PSD repair and explicit shrinkage are available, but
both are regularization choices rather than new biological information.

## Code by intent

```python
import noisecov as nc

sim = nc.simulate_measurement_error(n_cells=300, n_features=8, random_state=1)
X, sd = sim.X, sim.sd  # replace with your data; sd is a standard deviation, not a variance

# Latent covariance and correlation
covariance = nc.corrected_covariance(X, sd, psd="clip")
correlation = nc.covariance_to_correlation(covariance)

# Maximum likelihood
model = nc.HeteroscedasticGaussianCovariance().fit(X, sd)

# Many features: factor model with a chosen rank
rank = nc.select_n_factors(X, sd, ranks=range(1, 5)).n_factors
factors = nc.HeteroscedasticFactorAnalysis(rank).fit(X, sd)

# Intervals
intervals = nc.bootstrap_covariance(X, sd, n_resamples=100)
```

More tasks, including correlated noise, covariates, missing values, replicate checks, AnnData
and the command line, are in [Code by intent](https://bibymaths.github.io/noisecov/intents.html).

### For AI assistants

Point your tool at one of these:
[`llms.txt`](https://bibymaths.github.io/noisecov/llms.txt) (index),
[`llms-full.txt`](https://bibymaths.github.io/noisecov/llms-full.txt) (documentation and API in one file) or
[`api.json`](https://bibymaths.github.io/noisecov/api.json) (signatures, docstrings and task snippets).

## AnnData

> **Warning:** do not pass posterior means and SDs (from scVI or any Bayesian model) as the
> measurement and error layers. The corrected, maximum likelihood and factor estimators are
> only valid for noisy measurements with known, independent noise. Posterior means are already
> shrunk, so subtracting posterior variance can be worse than using the means uncorrected. See
> [why](https://bibymaths.github.io/noisecov/single-cell.html#why-posterior-summaries-fail).

```python
result = nc.from_anndata(
    adata,
    x_layer="measurement_mean",
    sd_layer="measurement_sd",
    genes=adata.var_names[adata.var["highly_variable"]],
    method="corrected",
)
```

Use `write=True` to receive a copied AnnData object with covariance and correlation in
`varp`. Input data are not overwritten by default.

## Methods

- `naive_covariance`: baseline that ignores measurement uncertainty.
- `corrected_covariance`: unbiased moment correction under known independent errors.
- `HeteroscedasticGaussianCovariance`: dense marginal maximum likelihood.
- `HeteroscedasticFactorAnalysis`: scalable low-rank-plus-diagonal latent covariance.

Raw UMI counts do not usually satisfy this Gaussian observation model. `noisecov` expects
meaningful measurement means and standard deviations on the analyzed scale; it does not infer
those uncertainties from counts.

## Simulation results

Simulated data with known truth: 1,500 cells, 10 features, block covariance and heteroscedastic
Gaussian errors whose standard deviations are given to the estimators. The factor model is given
the true rank (2).
Median over 100 seeds; lower is better. These are results under the model's own assumptions,
not evidence about real data.

<!-- BEGIN headline -->

| Estimator | Rel. Frobenius, median [IQR] | mean ± sd | Correlation RMSE, median [IQR] | mean ± sd | Converged |
| --- | ---: | ---: | ---: | ---: | ---: |
| Naive | 0.362 [0.312, 0.422] | 0.370 ± 0.083 | 0.161 [0.147, 0.176] | 0.161 ± 0.020 | n/a |
| Corrected | 0.082 [0.073, 0.093] | 0.084 ± 0.015 | 0.040 [0.035, 0.046] | 0.041 ± 0.009 | n/a |
| ML | 0.072 [0.065, 0.085] | 0.074 ± 0.015 | 0.033 [0.028, 0.037] | 0.033 ± 0.007 | 100% |
| Factor (rank 2) | 0.071 [0.061, 0.079] | 0.072 ± 0.016 | 0.029 [0.024, 0.033] | 0.030 ± 0.008 | 100% |

<!-- END headline -->

Reproduce with `uv run python benchmarks/multi_seed.py`
([raw output](https://github.com/bibymaths/noisecov/blob/main/results/multi_seed_metrics.json)). The iterative fits use the same stopping
tolerances as the single-seed example. Tightening them changes the factor model's error; see
[simulations](https://bibymaths.github.io/noisecov/simulations.html), which also covers the cases where noise-aware estimation
loses, including a misspecified `sd`.

`examples/ground_truth_demo.py` draws one of these datasets (seed 2026) with a figure. It is
an illustration only:

```bash
git clone https://github.com/bibymaths/noisecov && cd noisecov
uv run --extra examples python examples/ground_truth_demo.py
```

[Documentation](https://bibymaths.github.io/noisecov) ·
[Repository](https://github.com/bibymaths/noisecov) ·
[Citation](https://github.com/bibymaths/noisecov/blob/main/CITATION.cff)
(all versions: [doi:10.5281/zenodo.25186266](https://doi.org/10.5281/zenodo.25186266))
