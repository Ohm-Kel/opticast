"""The only sanctioned way to read processed sales.

Test-set isolation is enforced here, in code, rather than by convention:
- By default nothing after the last validation day (d_1913) can be read.
- Reading the test fold (F4) needs ``allow_test=True``, which only scripts/evaluate_test.py
  passes, and only after it has checked the pre-registration tag (Day 7).
- Every call is appended to an audit log, so the Day 7 acceptance check
  "no F4 reads before the tag" is a query on a file, not a promise.
"""

from __future__ import annotations

import inspect
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from opticast.config import BacktestConfig, DataConfig, load_backtest_config, load_data_config
from opticast.utils.logging import get_logger

log = get_logger(__name__)


class EdaBoundaryError(PermissionError):
    """Raised when EDA code asks for data after the EDA boundary (d_1829)."""


class TestSetAccessError(PermissionError):
    """Raised when code asks for test-fold data without the explicit test flag."""

    __test__ = False  # keep pytest from collecting this class


def resolve_read_limit(
    until_d: int | None, *, allow_test: bool, backtest: BacktestConfig, last_d: int
) -> int:
    """Return the last day index a caller may read, or raise ``TestSetAccessError``.

    ``until_d=None`` means "as far as permitted": the last validation day normally,
    the last data day only with ``allow_test=True``.
    """
    limit = backtest.last_non_test_d
    if until_d is None:
        return last_d if allow_test else limit
    if until_d < 1:
        raise ValueError(f"until_d must be >= 1, got {until_d}")
    if until_d > limit and not allow_test:
        raise TestSetAccessError(
            f"Reading up to d_{until_d} would expose the test fold "
            f"({backtest.test_fold.name} starts at d_{backtest.test_fold.window_start_d}). "
            "Only scripts/evaluate_test.py may pass allow_test=True."
        )
    return min(until_d, last_d)


def _caller() -> str:
    for frame in inspect.stack()[2:]:
        module = inspect.getmodule(frame.frame)
        name = module.__name__ if module else frame.filename
        if name != __name__:
            return f"{name}:{frame.lineno}"
    return "unknown"


def append_audit(audit_dir: Path, *, until_d: int, allow_test: bool, caller: str) -> None:
    """Append one JSON line describing a data read."""
    audit_dir.mkdir(parents=True, exist_ok=True)
    record = {
        "ts": datetime.now(tz=UTC).isoformat(),
        "until_d": until_d,
        "allow_test": allow_test,
        "caller": caller,
    }
    with (audit_dir / "loader_access.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def load_sales(
    until_d: int | None = None,
    *,
    allow_test: bool = False,
    data_config: DataConfig | None = None,
    backtest_config: BacktestConfig | None = None,
) -> pd.DataFrame:
    """Load processed sales up to ``until_d`` (inclusive), respecting the test boundary."""
    data_cfg = data_config or load_data_config()
    bt_cfg = backtest_config or load_backtest_config()
    limit = resolve_read_limit(
        until_d, allow_test=allow_test, backtest=bt_cfg, last_d=data_cfg.last_d
    )
    append_audit(data_cfg.paths.audit_dir, until_d=limit, allow_test=allow_test, caller=_caller())
    if not data_cfg.paths.processed_file.is_file():
        raise FileNotFoundError(
            f"{data_cfg.paths.processed_file} not found; run `make data` first."
        )
    df = pd.read_parquet(data_cfg.paths.processed_file, filters=[("d_num", "<=", limit)])
    df = df[df["d_num"] <= limit]  # defensive: never trust the reader's filter alone
    log.info("load_sales", extra={"until_d": limit, "allow_test": allow_test, "rows": len(df)})
    return df.reset_index(drop=True)


def load_eda_sales(
    until_d: int | None = None,
    *,
    data_config: DataConfig | None = None,
    backtest_config: BacktestConfig | None = None,
) -> pd.DataFrame:
    """Load sales for exploratory analysis, never beyond ``backtest.eda_max_d``.

    EDA shapes design choices (features, classes, flags). Looking at validation or test
    windows while making those choices would leak them into the design, so EDA stops at
    the last day before fold F1.
    """
    bt_cfg = backtest_config or load_backtest_config()
    limit = bt_cfg.eda_max_d
    if until_d is not None and until_d > limit:
        raise EdaBoundaryError(
            f"EDA may read only up to d_{limit} (the day before F1); asked for d_{until_d}."
        )
    return load_sales(
        until_d if until_d is not None else limit,
        allow_test=False,
        data_config=data_config,
        backtest_config=bt_cfg,
    )
