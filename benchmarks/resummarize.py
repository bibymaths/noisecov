"""Recompute the summaries in the committed result files from their stored runs.

Run with:
    uv run python benchmarks/resummarize.py

No estimator is refitted. For the sweep it also regenerates each dataset (deterministic
given the seed) to record the median true ``sd`` of every condition.
"""

from __future__ import annotations

import json

import numpy as np
from _experiment import ROOT, summarize, write_json
from sweep import make_data


def main() -> None:
    path = ROOT / "results/multi_seed_metrics.json"
    multi = json.loads(path.read_text(encoding="utf-8"))
    multi["summary"] = {k: summarize([r[k] for r in multi["runs"]]) for k in ("demo", "tight")}
    write_json(path, multi)

    path = ROOT / "results/sweep_metrics.json"
    sweep = json.loads(path.read_text(encoding="utf-8"))
    for record in sweep["conditions"]:
        record["summary"] = summarize(record["runs"])
        record["median_sd"] = float(
            np.median(
                [np.median(make_data(record["condition"], seed)[1]) for seed in sweep["seeds"]]
            )
        )
    write_json(path, sweep)


if __name__ == "__main__":
    main()
