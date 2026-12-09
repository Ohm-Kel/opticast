"""Direct LightGBM quantile models for protection-period (P-day) demand totals.

One global model per quantile level and per P, trained on the P-day target
y_P(s) = sales(s+1) + ... + sales(s+P) (``opticast.features.cumulative``). These quantiles set
order-up-to levels; they are never built by summing daily quantiles.

Training at fold cutoff c, for each P:
1. Training origins s satisfy s + P <= c and lie in the last ``train_window_days`` before
   c - P (optionally every ``origin_stride``-th day counting back from c - P).
2. Early stopping: fit on origins whose target ends by v = c - valid_days, validate on origins
   s >= v (targets inside v+1 .. c). Then refit on all training origins with that tree count.
3. Forecast at each review origin t >= c, using features built from sales <= t only. The
   model is not retrained between origins of the same fold: days after c are inputs, never
   training targets.

The "point" column of the output is the predicted median; the safety-stock policy (Day 6) uses
the sum of daily Tweedie points instead, as the specification requires.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from opticast.features.cumulative import (
    LOOKBACK,
    PERIOD_FEATURES,
    build_period_features,
    period_training_rows,
    with_calendar_rows,
)
from opticast.forecasting.quantiles import qcol
from opticast.models.base import LookAheadError, check_no_lookahead, period_frame
from opticast.models.lgbm import FittedInfo, LgbmSettings, fit_with_holdout
from opticast.utils.logging import get_logger
from opticast.utils.profiling import profile

log = get_logger(__name__)


class LightGBMCumulative:
    """Pinball-loss LightGBM models on the P-day target, fitted once per fold cutoff."""

    has_daily_product = False
    has_period_product = True

    def __init__(
        self, covariates: pd.DataFrame, settings: LgbmSettings, origin_stride: int = 1
    ) -> None:
        if origin_stride < 1:
            raise ValueError("origin_stride must be >= 1")
        self.covariates = covariates
        self.settings = settings
        self.origin_stride = origin_stride
        self.items = sorted(covariates["item_id"].unique())
        self.depts = sorted(covariates["dept_id"].unique())
        self.cutoff: int | None = None
        self.boosters: dict[tuple[int, int, float], Any] = {}
        self.fits: list[FittedInfo] = []

    @property
    def name(self) -> str:
        return "lgbm_cumulative"

    @property
    def cache_config(self) -> dict[str, object]:
        return {"settings": asdict(self.settings), "origin_stride": self.origin_stride}

    def begin_fold(self, cutoff_d: int) -> None:
        """Set the training cutoff for the following ``forecast_period`` calls."""
        self.cutoff = int(cutoff_d)

    def forecast_daily(
        self, history: pd.DataFrame, origin_d: int, horizon: int, levels: Sequence[float]
    ) -> pd.DataFrame:
        raise NotImplementedError("the cumulative model has no daily product")

    def _features(self, history: pd.DataFrame, origin_d: int, p: int, first_d: int) -> pd.DataFrame:
        recent = history[history["d_num"] >= first_d]
        frame = with_calendar_rows(recent, self.covariates, origin_d=origin_d, protection_period=p)
        return build_period_features(frame, p, items=self.items, depts=self.depts)

    def _train_rows(self, history: pd.DataFrame, cutoff: int, p: int) -> pd.DataFrame:
        last_origin = cutoff - p
        first_origin = last_origin - self.settings.train_window_days + 1
        feats = self._features(history, cutoff, p, first_origin - LOOKBACK)
        rows = period_training_rows(
            feats, cutoff_d=cutoff, protection_period=p, first_origin_d=first_origin
        )
        if self.origin_stride > 1:
            rows = rows[(last_origin - rows["d_num"]) % self.origin_stride == 0]
        return rows

    def _fit(self, history: pd.DataFrame, cutoff: int, p: int, levels: Sequence[float]) -> None:
        missing = [lv for lv in levels if (cutoff, p, float(lv)) not in self.boosters]
        if not missing:
            return
        train = self._train_rows(history, cutoff, p)
        boundary = cutoff - self.settings.valid_days
        inner = (train["d_num"] + p <= boundary).to_numpy()
        valid = (train["d_num"] >= boundary).to_numpy()
        for level in missing:
            params = self.settings.lgb_params(objective="quantile", alpha=float(level))
            params["metric"] = "quantile"
            with profile(f"{self.name}.P{p}.q{level:g}.{cutoff}") as prof:
                booster, trees = fit_with_holdout(
                    train, inner, valid, self.settings, params, list(PERIOD_FEATURES), "y"
                )
            self.boosters[(cutoff, p, float(level))] = booster
            self.fits.append(FittedInfo(f"P{p}.q{level:g}", cutoff, trees, len(train), prof))
            log.info(
                "lgbm_cumulative.fit",
                extra={
                    "P": p,
                    "level": level,
                    "cutoff": cutoff,
                    "trees": trees,
                    "rows": len(train),
                    "wall_s": round(prof.wall_s, 2),
                },
            )

    def forecast_period(
        self, history: pd.DataFrame, origin_d: int, protection_period: int, levels: Sequence[float]
    ) -> pd.DataFrame:
        """Quantiles of the total over origin+1 .. origin+P, from a model fitted at the cutoff."""
        check_no_lookahead(history, origin_d)
        if self.cutoff is None:
            raise RuntimeError("call begin_fold(cutoff) before forecasting")
        if origin_d < self.cutoff:
            raise LookAheadError(f"origin d_{origin_d} is before the fold cutoff d_{self.cutoff}")
        p = int(protection_period)
        self._fit(history[history["d_num"] <= self.cutoff], self.cutoff, p, levels)
        feats = self._features(history, origin_d, p, origin_d - LOOKBACK)
        rows = feats[feats["d_num"] == origin_d].sort_values("item_id")
        quantiles = np.column_stack(
            [
                np.asarray(
                    self.boosters[(self.cutoff, p, float(lv))].predict(rows[list(PERIOD_FEATURES)]),
                    dtype=float,
                )
                for lv in levels
            ]
        )
        items = rows["item_id"].astype(str).to_numpy()
        median_col = list(levels).index(0.5) if 0.5 in levels else len(levels) // 2
        out = period_frame(items, origin_d, p, quantiles[:, median_col], quantiles, levels)
        out["point"] = out[qcol(levels[median_col])]  # median after crossing repair
        return out
