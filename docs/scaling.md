# Scaling and benchmarks

| Operation | Time | Main additional memory |
|---|---:|---:|
| Naive/corrected covariance | $O(CG^2)$ | $O(G^2)$ |
| Eigenvalue PSD repair | $O(G^3)$ | $O(G^2)$ |
| Dense heteroscedastic MLE | $O(ICG^3)$ | $O(CG^2)$ in the current profiler |
| Factor ECM | roughly $O(ICGK^2)$ | $O(CG+CK^2+GK)$ |

$I$ is the number of iterations and $K\ll G$. The dense likelihood is intentionally
limited to moderate $G$. The factor estimator initializes with truncated SVD and keeps its
covariance factored until `covariance_` is requested.

`benchmarks/benchmark_estimators.py` defines representative cases at `(1000, 50)`,
`(5000, 100)`, and `(10000, 500)`. It omits dense MLE when the requested dimension would be
misleading or infeasible. Runtime depends strongly on BLAS, CPU, and the distribution of error
bars, so benchmark results are generated locally rather than advertised as universal numbers.

## Dense ML: vectorised objective

The objective and gradient were changed from a Python loop over observations to stacked
NumPy factorizations. Timed on an Intel i7-6700, before (commit `40c64bd`) and after, with
`benchmarks/benchmark_estimators.py --mle`. The objective is the median of five evaluations.
Outputs agree with the frozen fixtures, and both versions took the same number of iterations.

One BLAS thread:

<!-- BEGIN timings-1 -->

| Cells, features | Objective before (s) | Objective after (s) | 10-iteration fit before / after (s) | Peak traced MiB before / after |
| --- | ---: | ---: | ---: | ---: |
| 300, 15 | 0.0261 | 0.0049 | 0.34 / 0.05 | 1 / 3 |
| 1500, 10 | 0.1191 | 0.0094 | 1.08 / 0.09 | 3 / 6 |
| 1500, 25 | 0.1510 | 0.0403 | 1.88 / 0.55 | 16 / 36 |
| 1500, 50 | 0.2586 | 0.1509 | 3.03 / 1.85 | 60 / 144 |
| 1500, 100 | 0.6291 | 0.6478 | 7.52 / 7.77 | 235 / 246 |

<!-- END timings-1 -->

Default BLAS threads:

<!-- BEGIN timings-default -->

| Cells, features | Objective before (s) | Objective after (s) | 10-iteration fit before / after (s) | Peak traced MiB before / after |
| --- | ---: | ---: | ---: | ---: |
| 300, 15 | 0.0271 | 0.0043 | 0.40 / 0.07 | 1 / 3 |
| 1500, 10 | 0.1222 | 0.0140 | 1.16 / 0.11 | 3 / 6 |
| 1500, 25 | 0.1569 | 0.0405 | 2.07 / 0.66 | 16 / 36 |
| 1500, 50 | 0.3242 | 0.1626 | 4.29 / 2.06 | 60 / 144 |
| 1500, 100 | 0.8308 | 0.6375 | 10.19 / 8.43 | 235 / 246 |

<!-- END timings-default -->

- The speed-up is large when the number of features is small, where Python overhead dominated.
- It shrinks as G grows and is essentially absent at G = 100 with one thread: we expect the time there to be
  spent mostly inside LAPACK either way, though this was not profiled.
- Peak traced memory is **higher** after the change at most sizes. `tracemalloc` does not
  necessarily see allocations made inside compiled libraries, so read it as indicative only.

These are single runs on one machine, apart from the repeated objective evaluations.
