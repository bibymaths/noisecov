---
hide:
  - toc
---

# noisecov documentation

![noisecov: covariance with known measurement error](assets/brand/wordmark-light.svg){ .only-light width="520" }
![noisecov: covariance with known measurement error](assets/brand/wordmark-dark.svg){ .only-dark width="520" }

`noisecov` estimates covariance among latent features when every observation has a known,
possibly different Gaussian measurement uncertainty.

$$
\underbrace{\operatorname{Cov}(x)}_{\text{observed variability}}
=
\underbrace{\Sigma}_{\text{latent variability}}
+
\underbrace{\mathbb E[D_c]}_{\text{measurement variability}}.
$$

The package provides a transparent moment correction, a dense heteroscedastic likelihood and a
low-rank factor model. Every method takes an observations by features array.

!!! warning "Only as good as the error bars"
    The identity is useful only when the supplied uncertainty is meaningful on the analyzed
    scale. It is not a license to treat raw count data as Gaussian.

## Install

Until the first release on PyPI, install from the repository:

```bash
uv add "noisecov @ git+https://github.com/bibymaths/noisecov"
```

## One-screen workflow

```python
import noisecov as nc

sim = nc.simulate_measurement_error(n_cells=2000, n_features=20, random_state=4)
latent_cov = nc.corrected_covariance(sim.X, sim.sd, psd="clip")
latent_corr = nc.covariance_to_correlation(latent_cov)
```

## Where to go

| You want to | Read |
| --- | --- |
| Run it on your data | [Getting started](getting-started.md) |
| Pick an estimator | [Choosing a method](choosing-a-method.md) |
| Know how far to trust the result | [Assumptions and limitations](limitations.md), [uncertainty](uncertainty.md) |
| Look up a function | [API reference](api.md) |
