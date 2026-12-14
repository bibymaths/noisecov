"""The ProCan tables in the documentation must match the committed results."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_procan_tables_match_committed_results():
    assert "<!-- BEGIN " in (ROOT / "docs/real-data.md").read_text(encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "examples/real_data/procan_tables.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
