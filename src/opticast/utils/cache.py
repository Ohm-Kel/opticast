"""Content-addressed cache for expensive stage outputs (features, models, forecasts).

Key = SHA-256 of (stage name, input data hash, configuration, code version). Any change in
data, settings or source code yields a new key, so a stale result can never be reused, and
an unchanged stage is never recomputed. Values are pandas DataFrames stored as Parquet.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from typing import Any

import pandas as pd

from opticast.utils.hashing import sha256_mapping
from opticast.utils.logging import get_logger

log = get_logger(__name__)


@cache
def code_version() -> str:
    """Hash of every Python and SQL source file in the ``opticast`` package."""
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(p for p in package.rglob("*") if p.suffix in {".py", ".sql"}):
        digest.update(path.relative_to(package).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def cache_key(
    stage: str, *, data_hash: str, config: Mapping[str, Any], code: str | None = None
) -> str:
    """Deterministic key for one stage run."""
    return sha256_mapping(
        {
            "stage": stage,
            "data": data_hash,
            "config": dict(config),
            "code": code if code is not None else code_version(),
        }
    )


class FrameCache:
    """Directory of Parquet files keyed by ``cache_key``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path(self, stage: str, key: str) -> Path:
        return self.root / stage / f"{key}.parquet"

    def get_or_compute(
        self, stage: str, key: str, compute: Callable[[], pd.DataFrame]
    ) -> tuple[pd.DataFrame, bool]:
        """Return (frame, was_cached). Writes atomically so a crash never leaves a partial file."""
        target = self.path(stage, key)
        if target.is_file():
            log.info("cache.hit", extra={"stage": stage, "key": key[:12]})
            return pd.read_parquet(target), True
        frame = compute()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(".parquet.tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(target)
        log.info("cache.store", extra={"stage": stage, "key": key[:12], "rows": len(frame)})
        return frame, False
