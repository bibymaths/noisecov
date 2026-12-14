# Single-cell and AnnData

!!! warning "Do not pass posterior means and SDs as measurements and errors"

    The corrected, maximum likelihood and factor estimators are only valid for noisy
    measurements with known, independent noise: `x = truth + noise`. A posterior mean from
    scVI or any other Bayesian model is not such a measurement. It is already shrunk toward
    the prior, so subtracting the posterior variance removes that variance twice, and the
    result can be **worse than using the posterior means uncorrected**.

    See [the demonstration below](#why-posterior-summaries-fail).

AnnData follows cells × genes, which matches the public API.

```python
result = from_anndata(
    adata,
    x_layer="measurement_mean",
    sd_layer="measurement_sd",
    genes=adata.var_names[adata.var["highly_variable"]],
    method="corrected",
)
```

Use `write=True` to produce an output AnnData object. Dense covariance and correlation are
stored in `varp`; factor loadings are stored in `varm`. The original object is not modified by
default. When a gene subset is requested, output is a subset copy so `varp` remains aligned.

Sparse input layers are accepted, but the selected measurement/error blocks are densified.
The package estimates memory before dense covariance allocation. Select highly variable or
otherwise hypothesis-relevant genes before dense estimation.

The estimators are tried on real replicate measurements in
[real data](real-data.md), where correlated noise limits what a per-feature `sd` can do.

## Why posterior summaries fail

The law of total variance gives

$$
\operatorname{Var}(z) = \operatorname{Var}\big(\mathbb E[z\mid x]\big)
+ \mathbb E\big[\operatorname{Var}(z\mid x)\big].
$$

The covariance of posterior means is already *smaller* than the latent covariance, by the
average posterior covariance. Noise subtraction assumes the opposite.

[`benchmarks/posterior_summaries.py`](https://github.com/bibymaths/noisecov/blob/main/benchmarks/posterior_summaries.py)
simulates Gaussian data with known truth (1,500 cells, 10 features) and computes the posterior
exactly, so nothing below is due to approximate inference. Medians over 50 seeds
([raw output](https://github.com/bibymaths/noisecov/blob/main/results/posterior_summaries.json)):

<!-- BEGIN posterior -->

| Input and estimator | Rel. Frobenius | Correlation RMSE | trace / true trace |
| --- | ---: | ---: | ---: |
| `x`, naive | 0.371 | 0.162 | 1.557 |
| `x`, corrected (intended use) | 0.081 | 0.039 | 1.006 |
| `x`, ML (intended use) | 0.071 | 0.033 | 1.005 |
| posterior mean, naive | 0.144 | 0.099 | 0.787 |
| posterior mean, corrected (**misuse**) | 0.243 | 0.219 | 0.621 |
| posterior mean, ML (**misuse**) | 0.215 | 0.199 | 0.664 |
| posterior mean, naive + mean posterior variance | 0.058 | 0.037 | 1.003 |
| posterior mean, naive + mean posterior covariance | 0.041 | 0.016 | 1.003 |

<!-- END posterior -->

A trace ratio below 1 means latent variance has been lost.

The last two rows are not a recommended method. They work here because the posterior was
computed with the true mean and covariance as its prior, which a real analysis does not have.
The last row also needs the full posterior covariance between features, which per-feature
standard deviations discard.

## What scVI does and does not provide

scvi-tools models raw counts with count-based likelihoods and can return posterior or
posterior predictive samples. Those are not Gaussian measurement errors for expression.

A covariance estimated from posterior draws is also:

- **model-dependent:** the decoder and the low-dimensional latent space impose structure on
  which features can covary; and
- **possibly too small:** scVI uses variational inference, which "generally underestimates the
  variance of the posterior density"
  ([Blei, Kucukelbir and McAuliffe, 2017](https://doi.org/10.1080/01621459.2017.1285773)).
  This package has not measured the size of that effect for scVI.

`posterior_samples_to_gaussian(samples, acknowledge_shrinkage=True)` still summarizes a
`(draws, cells, genes)` array into per-entry means and standard deviations, for description or
plotting. It refuses to run without the acknowledgement. Do not feed its output to the
noise-aware estimators. `scvi-tools` remains an optional integration, not a covariance engine
or core dependency.
