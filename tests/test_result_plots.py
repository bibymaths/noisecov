"""Every figure script output can be rebuilt from the committed results."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_every_committed_plot_is_rebuilt_from_the_results(tmp_path):
    pytest.importorskip("matplotlib")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks/plot_results.py"), "--output", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    committed = {path.name for path in (ROOT / "results/plots").glob("*.pdf")}
    assert committed == {path.name for path in tmp_path.glob("*.pdf")}
