"""Download the LINCS P100 files of GEO series GSE101406 and verify them.

Run with:
    uv run python scripts/download_lincs_p100.py

Provenance is recorded in ``data/README.md``. The files are written to
``data/raw/lincs_p100`` and are not committed.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

DESTINATION = Path(__file__).resolve().parents[1] / "data/raw/lincs_p100"
SOURCE = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE101nnn/GSE101406/suppl/"
PREFIX = "GSE101406_Broad_LINCS_P100_"
# name, size in bytes, SHA-256
FILES = (
    (
        "Level2_RPT_n1713x96.gctx.gz",
        498_184,
        "6d040f57fb446de4bbcd64652ac1574e3f8cb896446ab4b215a951148fe31777",
    ),
    (
        "Level3_QCNORM_n1684x96.gctx.gz",
        552_798,
        "71d4c810d5836402da340241c79aa2fc2b8830280a2323278a9549978613440a",
    ),
    (
        "inst_info.txt.gz",
        14_288,
        "e47d5bfe4ed4060da137e26921ea2dbeed88635a6a156139dc7caa9f4e54fd2f",
    ),
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for suffix, size, checksum in FILES:
        path = DESTINATION / (PREFIX + suffix)
        if not path.exists() or sha256(path) != checksum:
            partial = path.with_name(path.name + ".partial")
            urllib.request.urlretrieve(SOURCE + PREFIX + suffix, partial)
            found = sha256(partial)
            if found != checksum or partial.stat().st_size != size:
                raise SystemExit(f"checksum mismatch for {path.name}: {found}; left at {partial}")
            partial.rename(path)
        print(f"verified {path}")


if __name__ == "__main__":
    main()
