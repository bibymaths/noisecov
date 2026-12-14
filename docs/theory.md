# Theory: what is established and what is not

## Model

For observations $c = 1,\dots,C$, independently,

$$
z_c \sim \mathcal N(B^\top q_c, \Sigma), \qquad x_c \mid z_c \sim \mathcal N(z_c, D_c),
$$

with $D_c$ known and independent of $z_c$. Without covariates $q_c = 1$.

## Derived here or standard

### The corrected estimator is unbiased before any repair

This needs less than the Gaussian model: observations independent, a common mean,
$\operatorname{Cov}(x_c) = \Sigma + D_c$, and $D_c$ fixed. Then

$$
\mathbb E\Big[\sum_c (x_c - \bar x)(x_c - \bar x)^\top\Big]
= \Big(1 - \tfrac1C\Big) \sum_c (\Sigma + D_c),
$$

so the unbiased sample covariance $S_X$ has $\mathbb E[S_X] = \Sigma + \frac1C\sum_c D_c$, and
$S_X - \frac1C\sum_c D_c$ has expectation $\Sigma$.

With covariates, let $M = I - Q(Q^\top Q)^{-1}Q^\top$, $R = MX$ and $\nu = C - \operatorname{rank}(Q)$.
Then $\mathbb E[R^\top R] = \nu\Sigma + \sum_c M_{cc} D_c$, which gives the leverage-weighted
correction the package uses.

Unbiasedness does **not** survive:

- **PSD repair or shrinkage.** With one feature, clipping returns $\max(S_X - \bar D, 0)$,
  whose expectation exceeds $\Sigma$ whenever $S_X - \bar D$ can be negative.
- **Wrong or data-dependent error bars.** If the supplied $D_c$ differ from the true ones, the
  bias is the average difference. Estimated error bars keep the result unbiased only if they
  are unbiased and independent of $X$.

### The marginal likelihood

Adding independent Gaussians gives $x_c \sim \mathcal N(B^\top q_c, \Sigma + D_c)$, so

$$
\ell(B,\Sigma) = -\frac12 \sum_c \Big[ G\log 2\pi + \log|\Sigma + D_c|
+ (x_c - B^\top q_c)^\top (\Sigma + D_c)^{-1} (x_c - B^\top q_c) \Big].
$$

For fixed $\Sigma$ the maximizer in $B$ is the generalized least squares solution.

### Loadings are not identifiable

For any orthogonal $R$, $(LR)(LR)^\top = LL^\top$. The likelihood depends on $L$ only through
$LL^\top$, so loadings and factor scores are determined at most up to rotation.

### The factor fit is an ECM algorithm

Treating the factors as missing data, each iteration maximizes the expected complete-data log
likelihood first over the loadings and mean coefficients and then over the uniquenesses. By the
general ECM result ([Meng and Rubin, 1993](https://doi.org/10.1093/biomet/80.2.267); EM:
[Dempster, Laird and Rubin, 1977](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)) exact
conditional maximization does not decrease the likelihood. The uniqueness step here is a
bounded numerical search with a floor, so this holds up to its tolerance and bounds.

### Missing values

With `allow_missing=True` each observation contributes the Gaussian density of its observed
entries. Ignoring why entries are missing is justified when they are missing at random in the
sense of [Rubin (1976)](https://doi.org/10.1093/biomet/63.3.581). Intensity-dependent dropout,
common in mass spectrometry, is not of that kind.

## Not established here

No claim is made about the following; none has been derived or cited for this setting.

- Consistency, asymptotic normality or efficiency of the maximum likelihood estimator when
  every observation has a different $D_c$.
- That L-BFGS-B or ECM finds the global maximum. `converged_` reports the stopping rule only.
- Uniqueness of the split of $\Sigma$ into $LL^\top$ and $\operatorname{diag}(\psi)$.
- Validity of the bootstrap or of observed-information standard errors. They are checked
  numerically in [uncertainty](uncertainty.md), within the conditions simulated there.
- That BIC selects the number of factors consistently. See [rank selection](rank-selection.md)
  for simulation results.

The papers cited were checked to exist with these titles, years and DOIs; the statements above
use their standard results and the papers were not re-read for this note.
