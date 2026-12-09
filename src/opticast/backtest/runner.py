"""Run a forecaster over the validation folds and score it.

For each fold:
- daily product: one origin (the cutoff), horizon 28, scored on the fold window;
- P-day product: weekly origins inside the window whose target lies fully inside it
  (``scored_origins``), scored against the realised P-day sums.
History passed to a model always ends at its origin; days inside the window before an origin
are legitimately known at that origin (the model is not retrained on them).

Every forecast call is profiled and cached; every fold's metrics go to the tracker.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
import pandas as pd

from opticast.backtest.folds import scored_origins
from opticast.backtest.metrics import (
    central_intervals,
    interval_metrics,
    naive_scales,
    pinball,
    point_metrics,
    quantile_grid_cdf,
    quantile_metrics,
    randomised_pit,
    revenue_weights,
)
from opticast.config import Fold
from opticast.forecasting.quantiles import qcol, quantile_columns
from opticast.models.base import Forecaster
from opticast.utils.cache import FrameCache, cache_key
from opticast.utils.logging import get_logger
from opticast.utils.profiling import profile

log = get_logger(__name__)


class Tracker(Protocol):
    """Where per-fold parameters and metrics are logged (MLflow in production)."""

    def log_run(
        self, run_name: str, params: dict[str, Any], metrics: dict[str, float], tags: dict[str, str]
    ) -> None: ...


@dataclass
class BacktestSettings:
    """Everything that determines a backtest's output (and therefore its cache key)."""

    horizon: int
    daily_levels: Sequence[float]
    protection_levels: Sequence[float]
    protection_periods: Sequence[int]
    seed: int = 42
    data_hash: str = "unknown"
    extra: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "horizon": self.horizon,
            "daily_levels": list(self.daily_levels),
            "protection_levels": list(self.protection_levels),
            "protection_periods": list(self.protection_periods),
            "seed": self.seed,
            **self.extra,
        }


def _cached(
    cache: FrameCache | None,
    stage: str,
    settings: BacktestSettings,
    config: dict[str, Any],
    compute: Any,
) -> tuple[pd.DataFrame, bool]:
    if cache is None:
        return compute(), False
    base = settings.as_dict()
    if stage.startswith("forecast_period/"):
        # A P-day forecast depends on its own P (in ``config``), not on which other P values
        # the run includes, so running P = 10 first and 8 and 14 later reuses the P = 10 files.
        base.pop("protection_periods")
        base.pop("horizon")
    key = cache_key(stage, data_hash=settings.data_hash, config={**base, **config})
    return cache.get_or_compute(stage, key, compute)


def score_daily(
    forecast: pd.DataFrame,
    actuals: pd.DataFrame,
    history: pd.DataFrame,
    levels: Sequence[float],
    cutoff: int,
    rng: np.random.Generator,
) -> dict[str, float]:
    """Point, quantile, interval and PIT metrics for one daily forecast."""
    frame = forecast.merge(actuals, on=["item_id", "target_d"], how="inner")
    scales = naive_scales(history)
    weights = revenue_weights(history, last_d=cutoff)
    metrics = point_metrics(frame, scales, weights)
    metrics.update(quantile_metrics(frame, scales, levels, quantile_columns(levels)))
    for nominal, lower, upper in central_intervals(levels):
        metrics.update(interval_metrics(frame, qcol(lower), qcol(upper), nominal))
    cdf = quantile_grid_cdf(frame[quantile_columns(levels)].to_numpy(), levels)
    pit = randomised_pit(frame["y"].to_numpy(), cdf, rng)
    counts, _ = np.histogram(pit, bins=10, range=(0.0, 1.0))
    for i, share in enumerate(counts / max(len(pit), 1)):
        metrics[f"pit_bin_{i}"] = float(share)
    metrics["rows_scored"] = float(len(frame))
    return metrics


def realised_period_sums(
    sales: pd.DataFrame,
    origin_d: int,
    protection_period: int,
) -> pd.DataFrame:
    """Sum of sales over days origin+1 .. origin+P, only for items observed on all P days."""
    window = sales[sales["d_num"].between(origin_d + 1, origin_d + protection_period)]
    grouped = window.groupby("item_id")["sales"].agg(["sum", "size"])
    complete = grouped[grouped["size"] == protection_period]
    return complete["sum"].rename("y").reset_index()


def score_period(
    frame: pd.DataFrame, scales: pd.DataFrame, levels: Sequence[float], protection_period: int
) -> dict[str, float]:
    """Pinball losses and one-sided hit rates P(y <= q_tau) for P-day quantiles.

    ``frame`` holds one row per (item, origin) with the forecast columns and realised ``y``.
    """
    y = frame["y"].to_numpy()
    losses = np.column_stack([pinball(y, frame[qcol(lv)].to_numpy(), lv) for lv in levels])
    per_item = pd.Series(losses.mean(axis=1), index=frame["item_id"])
    scale = scales.set_index("item_id")["mae_scale"].reindex(per_item.index) * protection_period
    metrics = {
        "pinball_mean": float(losses.mean()),
        "scaled_pinball": float((per_item / scale)[scale > 0].mean()),
        "rows_scored": float(len(frame)),
    }
    for lv in levels:
        metrics[f"hit_{lv:.3f}"] = float((y <= frame[qcol(lv)].to_numpy()).mean())
    return metrics


def run_backtest(
    model: Forecaster,
    sales: pd.DataFrame,
    folds: Sequence[Fold],
    settings: BacktestSettings,
    *,
    tracker: Tracker | None = None,
    cache: FrameCache | None = None,
    frames: dict[tuple[str, str, int], pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Score ``model`` on ``folds``; return one row per (fold, product, P) with metrics.

    Models may set ``has_daily_product`` / ``has_period_product`` to False to skip a product,
    and may define ``begin_fold(cutoff)`` to learn the fold's training cutoff (models fitted
    once per fold, then applied at later review origins). If ``frames`` is given, the scored
    item-level forecast frames (with realised ``y``) are stored in it under
    (fold, product, P); they feed calibration and never leave the machine.
    """
    if any(fold.role == "test" for fold in folds):
        raise PermissionError(
            "run_backtest is for validation folds; the test fold has its own "
            "pre-registered script."
        )
    rng = np.random.default_rng(settings.seed)
    rows: list[dict[str, Any]] = []
    for fold in folds:
        history = sales[sales["d_num"] <= fold.train_end_d]
        actuals = sales[sales["d_num"].between(fold.window_start_d, fold.window_end_d)][
            ["item_id", "d_num", "sales"]
        ].rename(columns={"d_num": "target_d", "sales": "y"})
        model_cfg = dict(getattr(model, "cache_config", {}))
        begin = getattr(model, "begin_fold", None)
        if callable(begin):
            begin(fold.train_end_d)
        if getattr(model, "has_daily_product", True):
            row = _daily_row(model, fold, history, actuals, settings, model_cfg, cache, rng, frames)
            rows.append(row)
            _log(tracker, model.name, fold.name, "daily", 0, settings, row)

        scales = naive_scales(history)
        periods = settings.protection_periods if getattr(model, "has_period_product", True) else []
        for p in periods:
            pieces = []
            wall = 0.0
            for origin in scored_origins(fold, p):
                hist_t = sales[sales["d_num"] <= origin]
                with profile(f"{model.name}.{fold.name}.P{p}.{origin}") as prof_p:
                    fc, _ = _cached(
                        cache,
                        f"forecast_period/{model.name}",
                        settings,
                        {"fold": fold.name, "origin": origin, "P": p, "model": model_cfg},
                        lambda h=hist_t, o=origin, pp=p: _period_or_empty(
                            model, h, o, pp, settings.protection_levels
                        ),
                    )
                wall += prof_p.wall_s
                if fc.empty:
                    continue
                realised = realised_period_sums(sales, origin, p)
                pieces.append(fc.merge(realised, on="item_id", how="inner"))
            if not pieces:
                continue
            joined = pd.concat(pieces, ignore_index=True)
            if frames is not None:
                frames[(fold.name, "period", p)] = joined
            pmetrics = score_period(joined, scales, settings.protection_levels, p)
            pmetrics["forecast_wall_s"] = wall
            rows.append(
                {
                    "model": model.name,
                    "fold": fold.name,
                    "product": "period",
                    "P": p,
                    "cached": False,
                    **pmetrics,
                }
            )
            _log(tracker, model.name, fold.name, "period", p, settings, pmetrics)
    return pd.DataFrame(rows)


def _daily_row(
    model: Forecaster,
    fold: Fold,
    history: pd.DataFrame,
    actuals: pd.DataFrame,
    settings: BacktestSettings,
    model_cfg: dict[str, Any],
    cache: FrameCache | None,
    rng: np.random.Generator,
    frames: dict[tuple[str, str, int], pd.DataFrame] | None,
) -> dict[str, Any]:
    """Forecast, score and (optionally) keep the daily product of one fold."""
    with profile(f"{model.name}.{fold.name}.daily") as prof:
        forecast, was_cached = _cached(
            cache,
            f"forecast_daily/{model.name}",
            settings,
            {"fold": fold.name, "origin": fold.train_end_d, "model": model_cfg},
            lambda: model.forecast_daily(
                history, fold.train_end_d, settings.horizon, settings.daily_levels
            ),
        )
    if frames is not None:
        frames[(fold.name, "daily", 0)] = forecast.merge(
            actuals, on=["item_id", "target_d"], how="inner"
        )
    metrics = score_daily(forecast, actuals, history, settings.daily_levels, fold.train_end_d, rng)
    metrics.update(prof.as_metrics("forecast_"))
    return {
        "model": model.name,
        "fold": fold.name,
        "product": "daily",
        "P": 0,
        "cached": was_cached,
        **metrics,
    }


def _period_or_empty(
    model: Forecaster, history: pd.DataFrame, origin: int, p: int, levels: Sequence[float]
) -> pd.DataFrame:
    result = model.forecast_period(history, origin, p, levels)
    return result if result is not None else pd.DataFrame()


def _log(
    tracker: Tracker | None,
    model: str,
    fold: str,
    product: str,
    p: int,
    settings: BacktestSettings,
    metrics: Mapping[str, Any],
) -> None:
    if tracker is None:
        return
    clean = {k: v for k, v in metrics.items() if isinstance(v, float) and np.isfinite(v)}
    tracker.log_run(
        run_name=f"{model}-{fold}-{product}" + (f"-P{p}" if p else ""),
        params={
            "model": model,
            "fold": fold,
            "product": product,
            "P": p,
            **{k: str(v) for k, v in settings.as_dict().items()},
        },
        metrics=clean,
        tags={"data_hash": settings.data_hash, "stage": "validation"},
    )
