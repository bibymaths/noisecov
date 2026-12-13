"""The experiment summaries must not favour one of two identical estimators."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
from _experiment import summarize


def test_tied_estimators_are_both_counted_as_lowest():
    def row(error):
        return {"relative_frobenius_error": error, "correlation_rmse": 0.1}

    summary = summarize([{"a": row(0.1), "b": row(0.1), "c": row(0.2)}])
    assert summary["a"]["fraction_lowest_frobenius"] == 1.0
    assert summary["b"]["fraction_lowest_frobenius"] == 1.0
    assert summary["c"]["fraction_lowest_frobenius"] == 0.0
