"""Content hashes used for data lineage, caching and pre-registration."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

_CHUNK = 1 << 20


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 of a file, read in 1 MiB chunks so large CSVs fit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_files(paths: Iterable[Path]) -> dict[str, str]:
    """Hash several files, keyed by file name, in a stable (sorted) order."""
    return {path.name: sha256_file(path) for path in sorted(paths, key=lambda p: p.name)}


def sha256_mapping(mapping: Mapping[str, Any]) -> str:
    """Hash a JSON-serialisable mapping independent of key order."""
    canonical = json.dumps(mapping, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()
