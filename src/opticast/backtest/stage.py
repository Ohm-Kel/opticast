"""``opticast baselines``: score the three baselines on F1-F3 and write a validation report.

Only validation folds are used. The report is generated from the results table; no number is
written by hand. Results are aggregate metrics (no item-level values), so the report can be
published under the data licence (ADR 0006).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from opticast.backtest.runner import BacktestSettings, Tracker, run_backtest
from opticast.config import (
    BacktestConfig,
    DataConfig,
    ForecastConfig,
    InventoryConfig,
)
from opticast.data.loader import load_sales
from opticast.models.base import Forecaster
from opticast.models.croston_sba import CrostonSBA
from opticast.models.empirical import EmpiricalQuantile
from opticast.models.seasonal_naive import SeasonalNaive
from opticast.utils.cache import FrameCache
from opticast.utils.logging import get_logger
from opticast.utils.seeds import seed_everything

log = get_logger(__name__)

DAILY_COLUMNS = [
    "wrmsse",
    "rmsse_mean",
    "mae",
    "bias",
    "scaled_pinball",
    "coverage_50",
    "coverage_80",
    "coverage_90",
    "coverage_nondegenerate_90",
    "degenerate_share_90",
    "forecast_wall_s",
]
PERIOD_COLUMNS = [
    "scaled_pinball",
    "hit_0.500",
    "hit_0.800",
    "hit_0.900",
    "hit_0.950",
    "hit_0.990",
    "forecast_wall_s",
]


def baseline_models(forecast_cfg: ForecastConfig) -> list[Forecaster]:
    window = forecast_cfg.history_window
    return [
        SeasonalNaive(window=window),
        CrostonSBA(alpha=forecast_cfg.sba_alpha, window=window),
        EmpiricalQuantile(window=window),
    ]


def _table(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame[["model", "fold", *[c for c in columns if c in frame.columns]]].copy()
    header = "| " + " | ".join(shown.columns) + " |"
    rule = "| " + " | ".join("---" for _ in shown.columns) + " |"
    lines = []
    for row in shown.itertuples(index=False):
        cells = [f"{v:.4f}" if isinstance(v, float) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join([header, rule, *lines])


MEAN_LABEL = "F1-F3 mean"


def with_fold_mean(frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Append one F1-F3 mean row per model, ordered F1, F2, F3, mean within each model."""
    cols = [c for c in columns if c in frame.columns]
    mean = frame.groupby("model", as_index=False)[cols].mean()
    mean["fold"] = MEAN_LABEL
    table = pd.concat([frame, mean], ignore_index=True)
    order = table["fold"].eq(MEAN_LABEL).astype(int)
    return (
        table.assign(_mean_last=order)
        .sort_values(["model", "_mean_last", "fold"], kind="stable")
        .drop(columns="_mean_last")
        .reset_index(drop=True)
    )


def write_report(results: pd.DataFrame, path: Path, *, data_hash: str, p_default: int) -> Path:
    """Validation-only Markdown report with per-fold rows and the F1-F3 mean."""
    with_mean = with_fold_mean

    daily = with_mean(results[results["product"] == "daily"], DAILY_COLUMNS)
    period = with_mean(
        results[(results["product"] == "period") & (results["P"] == p_default)], PERIOD_COLUMNS
    )
    text = f"""# Baselines: validation folds F1-F3

Generated {datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M UTC')} by `opticast baselines`.
Validation only; the test fold F4 was not read. Data content hash: `{data_hash}`.
These are diagnostics for model development, not evidence for any hypothesis.

## Daily forecasts (origin = fold cutoff, horizon 28)

Coverage uses inclusive bounds; `degenerate_share_90` is the share of 90% intervals with
equal bounds (usually [0, 0]), which count every zero day as covered.

{_table(daily, DAILY_COLUMNS)}

## Protection-period totals (P = {p_default}, weekly origins inside each window)

`hit_tau` is the share of realised totals at or below the tau-quantile; a calibrated
quantile has hit rate close to tau.

{_table(period, PERIOD_COLUMNS)}
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def run_baselines(
    data_cfg: DataConfig,
    backtest_cfg: BacktestConfig,
    forecast_cfg: ForecastConfig,
    inventory_cfg: InventoryConfig,
    *,
    repo_root: Path,
    tracker: Tracker | None = None,
    models: list[Forecaster] | None = None,
) -> pd.DataFrame:
    """Score baselines on validation folds; write results, report and log to the tracker."""
    seed_everything(forecast_cfg.seed)
    validation = [f for f in backtest_cfg.folds if f.role == "validation"]
    last_d = max(f.window_end_d for f in validation)
    sales = load_sales(last_d, data_config=data_cfg, backtest_config=backtest_cfg)
    manifest = data_cfg.paths.manifest_file
    data_hash = (
        json.loads(manifest.read_text())["processed_content_sha256"]
        if manifest.is_file()
        else "unknown"
    )
    p_default = inventory_cfg.default_protection_period
    settings = BacktestSettings(
        horizon=backtest_cfg.horizon,
        daily_levels=forecast_cfg.daily_levels,
        protection_levels=forecast_cfg.protection_levels,
        protection_periods=[p_default],  # P = 8 and 14 follow on Day 5 if timing allows
        seed=forecast_cfg.seed,
        data_hash=data_hash,
        extra={"history_window": forecast_cfg.history_window, "sba_alpha": forecast_cfg.sba_alpha},
    )
    cache = FrameCache(repo_root / "artifacts" / "cache")
    frames = []
    for model in models or baseline_models(forecast_cfg):
        log.info("baseline.start", extra={"model": model.name})
        frames.append(
            run_backtest(model, sales, validation, settings, tracker=tracker, cache=cache)
        )
    results = pd.concat(frames, ignore_index=True)
    out_dir = repo_root / "artifacts" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_parquet(out_dir / "validation_baselines.parquet", index=False)
    write_report(
        results,
        repo_root / "reports" / "validation" / "baselines.md",
        data_hash=data_hash,
        p_default=p_default,
    )
    return results
