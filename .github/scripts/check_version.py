"""Fail unless the tag, pyproject.toml, __version__ and CITATION.cff agree.

Run with:
    python3 .github/scripts/check_version.py v0.1.0
"""

import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def declared_versions() -> dict[str, str]:
    init = (ROOT / "src/noisecov/__init__.py").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    return {
        "pyproject.toml": project["project"]["version"],
        "src/noisecov/__init__.py": re.search(r'^__version__ = "(.+)"$', init, re.M)[1],
        "CITATION.cff": re.search(r"^version: (\S+)$", citation, re.M)[1],
    }


def main(tag: str) -> None:
    wrong = {name: v for name, v in declared_versions().items() if f"v{v}" != tag}
    if wrong:
        raise SystemExit(f"tag {tag} does not match {wrong}")


if __name__ == "__main__":
    main(sys.argv[1])
