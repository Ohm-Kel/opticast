"""Global LightGBM models for the daily product: a Tweedie point model and quantile models.

One model is fitted across all items (a "global" model, as in the M5 winners), so sparse items
borrow strength from busy ones. The Tweedie loss suits counts with many zeros: for
1 < power < 2 it is a compound Poisson-gamma distribution with a point mass at zero.

Training at cutoff c (direct strategy, features from ``opticast.features.daily``):
1. Fit on target days in [c - W + 1, c - 28], validate on [c - 27, c]; early stopping picks
   the number of trees. The validation days lie inside the training window, never after c.
2. Refit on [c - W + 1, c] with that number of trees, so the most recent 28 days are used.
3. Predict days c + 1 .. c + 28.

Quantile models use LightGBM's quantile (pinball) objective, one model per level; they do not
depend on the Tweedie power, so variants share them through ``QuantileBank``.

Reproducibility: deterministic=True, force_col_wise=True, fixed num_threads and seeds. Same
machine and lockfile -> identical predictions; across machines small float differences are
possible (CLAUDE.md tolerance).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from opticast.features.daily import FEATURES, build_daily_features, training_rows, with_future_rows
from opticast.forecasting.quantiles import qcol, sort_and_clip
from opticast.models.base import check_no_lookahead
from opticast.utils.logging import get_logger
from opticast.utils.profiling import Profile, profile

log = get_logger(__name__)
MAX_LAG = 56 + 28  # oldest sales day any feature can reach, plus rolling window


@dataclass(frozen=True)
class LgbmSettings:
    """Model configuration (``configs/models/lgbm.yaml``)."""

    params: dict[str, Any]
    train_window_days: int = 730
    valid_days: int = 28
    num_boost_round: int = 2000
    early_stopping_rounds: int = 50
    num_threads: int = 8
    seed: int = 42
    tweedie_powers: tuple[float, ...] = (1.1, 1.3, 1.5)

    @classmethod
    def from_yaml(cls, path: Path, seed: int = 42) -> LgbmSettings:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return cls(
            params=dict(raw["params"]),
            train_window_days=int(raw["train_window_days"]),
            valid_days=int(raw["valid_days"]),
            num_boost_round=int(raw["num_boost_round"]),
            early_stopping_rounds=int(raw["early_stopping_rounds"]),
            num_threads=int(raw["num_threads"]),
            seed=seed,
            tweedie_powers=tuple(float(p) for p in raw["tweedie_powers"]),
        )

    def lgb_params(self, **objective: Any) -> dict[str, Any]:
        return {
            **self.params,
            **objective,
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": self.num_threads,
            "seed": self.seed,
            "bagging_seed": self.seed,
            "feature_fraction_seed": self.seed,
            "data_random_seed": self.seed,
            "verbosity": -1,
        }


def fit_booster(
    train: pd.DataFrame,
    settings: LgbmSettings,
    params: dict[str, Any],
) -> tuple[Any, int]:
    """Daily model: early-stop on the last ``valid_days`` target days, then refit on all."""
    last = int(train["d_num"].max())
    inner = train["d_num"] <= last - settings.valid_days
    return fit_with_holdout(
        train, inner.to_numpy(), (~inner).to_numpy(), settings, params, list(FEATURES), "sales"
    )


def fit_with_holdout(
    train: pd.DataFrame,
    inner_mask: np.ndarray,
    valid_mask: np.ndarray,
    settings: LgbmSettings,
    params: dict[str, Any],
    features: list[str],
    target: str,
) -> tuple[Any, int]:
    """Early-stop on ``valid_mask`` rows while training on ``inner_mask`` rows, then refit
    every row of ``train`` with the chosen number of trees. Both masks lie inside ``train``,
    so no row after the caller's cutoff is ever touched."""
    import lightgbm as lgb  # noqa: PLC0415  (optional heavy dependency)

    inner = train[inner_mask]
    valid = train[valid_mask]
    if inner.empty or valid.empty:
        raise ValueError("early stopping needs non-empty training and validation rows")
    dtrain = lgb.Dataset(inner[features], inner[target], free_raw_data=False)
    dvalid = lgb.Dataset(valid[features], valid[target], reference=dtrain, free_raw_data=False)
    probe = lgb.train(
        params,
        dtrain,
        num_boost_round=settings.num_boost_round,
        valid_sets=[dvalid],
        callbacks=[lgb.early_stopping(settings.early_stopping_rounds, verbose=False)],
    )
    best = max(int(probe.best_iteration or settings.num_boost_round), 1)
    full = lgb.Dataset(train[features], train[target])
    return lgb.train(params, full, num_boost_round=best), best


@dataclass
class QuantileBank:
    """Quantile predictions per (origin, horizon, level), shared by every Tweedie variant."""

    predictions: dict[tuple[int, int, float], np.ndarray] = field(default_factory=dict)


@dataclass
class FittedInfo:
    """What one fit did: for logging and the benchmark report."""

    label: str
    origin_d: int
    trees: int
    train_rows: int
    profile: Profile


class LightGBMDaily:
    """Tweedie point model plus pinball-loss quantile models, refitted at each cutoff."""

    has_period_product = False  # P-day quantiles come from LightGBMCumulative

    def __init__(
        self,
        covariates: pd.DataFrame,
        settings: LgbmSettings,
        tweedie_power: float,
        quantile_bank: QuantileBank | None = None,
    ) -> None:
        self.covariates = covariates
        self.settings = settings
        self.power = tweedie_power
        self.bank = quantile_bank or QuantileBank()
        self.fits: list[FittedInfo] = []
        self.importance: dict[int, pd.Series] = {}
        self.items = sorted(covariates["item_id"].unique())
        self.depts = sorted(covariates["dept_id"].unique())

    @property
    def cache_config(self) -> dict[str, object]:
        return {"settings": asdict(self.settings), "power": self.power}

    @property
    def name(self) -> str:
        return f"lgbm_tweedie_{self.power:g}"

    def _frames(
        self, history: pd.DataFrame, origin_d: int, horizon: int
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        check_no_lookahead(history, origin_d)
        first = origin_d - self.settings.train_window_days - MAX_LAG
        recent = history[history["d_num"] > first]
        frame = with_future_rows(recent, self.covariates, origin_d=origin_d, horizon=horizon)
        feats = build_daily_features(frame, items=self.items, depts=self.depts)
        train = training_rows(
            feats, cutoff_d=origin_d, first_d=origin_d - self.settings.train_window_days + 1
        )
        future = feats[feats["d_num"] > origin_d].sort_values(["item_id", "d_num"])
        return train, future

    def _fit_predict(
        self,
        label: str,
        train: pd.DataFrame,
        future: pd.DataFrame,
        params: dict[str, Any],
        origin_d: int,
    ) -> np.ndarray:
        with profile(f"{self.name}.{label}.{origin_d}") as prof:
            booster, trees = fit_booster(train, self.settings, params)
            predictions = booster.predict(future[list(FEATURES)])
        self.fits.append(FittedInfo(label, origin_d, trees, len(train), prof))
        if label == "point":
            self.importance[origin_d] = pd.Series(
                booster.feature_importance(importance_type="gain"), index=list(FEATURES)
            )
        log.info(
            "lgbm.fit",
            extra={
                "model": self.name,
                "label": label,
                "origin": origin_d,
                "trees": trees,
                "wall_s": round(prof.wall_s, 2),
            },
        )
        return np.asarray(predictions, dtype=float)

    def forecast_daily(
        self, history: pd.DataFrame, origin_d: int, horizon: int, levels: Sequence[float]
    ) -> pd.DataFrame:
        train, future = self._frames(history, origin_d, horizon)
        point = self._fit_predict(
            "point",
            train,
            future,
            self.settings.lgb_params(
                objective="tweedie", tweedie_variance_power=self.power, metric="tweedie"
            ),
            origin_d,
        )
        out = pd.DataFrame(
            {
                "item_id": future["item_id"].astype(str).to_numpy(),
                "origin_d": origin_d,
                "target_d": future["d_num"].to_numpy(),
                "horizon": future["d_num"].to_numpy() - origin_d,
                "point": point,
            }
        )
        for level in levels:
            key = (origin_d, horizon, float(level))
            if key not in self.bank.predictions:
                self.bank.predictions[key] = self._fit_predict(
                    f"q{level:g}",
                    train,
                    future,
                    self.settings.lgb_params(
                        objective="quantile", alpha=float(level), metric="quantile"
                    ),
                    origin_d,
                )
            out[qcol(level)] = self.bank.predictions[key]
        return sort_and_clip(out, levels)

    def forecast_period(
        self, history: pd.DataFrame, origin_d: int, protection_period: int, levels: Sequence[float]
    ) -> pd.DataFrame | None:
        return None
