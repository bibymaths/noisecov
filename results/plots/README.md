# Figures of the committed results

Vector PDFs at print size for one poster column, written by `benchmarks/plot_results.py` from
the JSON files in `results/`. Do not edit them by hand.

```bash
uv run --extra examples python benchmarks/plot_results.py
```

| File | Shows | Source |
| --- | --- | --- |
| `simulation_headline.pdf` | Errors over 100 seeds | `multi_seed_metrics.json` |
| `simulation_sweep_frobenius.pdf`, `simulation_sweep_correlation.pdf` | Sweeps over size, noise and structure | `sweep_metrics.json` |
| `simulation_single_seed.pdf` | One illustrative dataset | `ground_truth_metrics.json` |
| `posterior_summaries_misuse.pdf` | Posterior means as input | `posterior_summaries.json` |
| `scaling_ml_timings.pdf` | ML run time before and after vectorising | `benchmarks/*.json` |
| `uncertainty_coverage.pdf` | Coverage of nominal 95% intervals | `uncertainty_coverage.json` |
| `rank_selection.pdf` | Recovery of a known rank | `rank_selection.json` |
| `procan_*.pdf` | ProCan proteomics replicates | `procan/*.json` |
| `p100_*.pdf` | LINCS P100 phosphoproteomics replicates | `p100/*.json` |

The bootstrap figures show medians; on real data several are smaller in size than the point
differences (see the two real-data pages). Read them with the captions on those pages.
