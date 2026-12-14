"""The published tables must match the committed result files."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_published_tables_match_committed_results():
    for path in (
        "README.md",
        "docs/simulations.md",
        "docs/single-cell.md",
        "docs/scaling.md",
        "docs/uncertainty.md",
        "docs/rank-selection.md",
    ):
        assert "<!-- BEGIN " in (ROOT / path).read_text(encoding="utf-8"), path
    completed = subprocess.run(
        [sys.executable, str(ROOT / "benchmarks/render_docs.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
