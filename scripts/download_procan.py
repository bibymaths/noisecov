"""Download the ProCan-DepMapSanger replicate-level proteomics files and verify them.

Run with:
    uv run python scripts/download_procan.py

Source: figshare record 10.6084/m9.figshare.19345397 (version 1). Provenance is recorded
in ``data/README.md``. The files are written to ``data/raw/procan`` and are not committed.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

DESTINATION = Path(__file__).resolve().parents[1] / "data/raw/procan"
# name, figshare file id, size in bytes, SHA-256
FILES = (
    (
        "ProCan-DepMapSanger_protein_matrix_8498_replicates.txt",
        34411235,
        519_017_532,
        "44cbce3497bc58e95ae41082a43b446aae61e1f82a66900ff17a32b184d3f27b",
    ),
    (
        "ProCan-DepMapSanger_mapping_file_replicates.txt",
        34411136,
        989_000,
        "823d4469d90cabe2df8e8899bffe069c71a98faa21c61d1ffa3febcb745ea300",
    ),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    DESTINATION.mkdir(parents=True, exist_ok=True)
    for name, file_id, size, checksum in FILES:
        path = DESTINATION / name
        if not path.exists() or sha256(path) != checksum:
            partial = path.with_suffix(".partial")
            urllib.request.urlretrieve(f"https://ndownloader.figshare.com/files/{file_id}", partial)
            found = sha256(partial)
            if found != checksum or partial.stat().st_size != size:
                raise SystemExit(f"checksum mismatch for {name}: {found}; left at {partial}")
            partial.rename(path)
        print(f"verified {path}")


if __name__ == "__main__":
    main()
