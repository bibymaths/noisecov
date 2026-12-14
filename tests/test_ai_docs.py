"""The snippets offered to people and AI tools must run, and the AI files must be current."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def python_blocks(path: str, start: str = "") -> list[str]:
    text = (ROOT / path).read_text(encoding="utf-8")
    text = text[text.index(start) :]
    if start:
        text = text.split("\n## ")[0]
    return re.findall(r"```python\n(.*?)```", text, re.S)


SETUP, *SNIPPETS = python_blocks("docs/intents.md")


@pytest.mark.parametrize("snippet", SNIPPETS, ids=range(len(SNIPPETS)))
def test_intent_snippet_runs(snippet):
    if "anndata" in snippet:
        pytest.importorskip("anndata")
    namespace: dict[str, object] = {}
    exec(SETUP, namespace)
    exec(snippet, namespace)


def test_readme_snippets_by_intent_run():
    blocks = python_blocks("README.md", "## Code by intent")
    assert blocks
    for block in blocks:
        exec(block, {})


def test_ai_files_match_the_source():
    completed = subprocess.run(
        [sys.executable, str(ROOT / "tools/build_llms.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
