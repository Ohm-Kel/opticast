"""Features for the direct daily model: every sales-based feature for day d uses sales <= d - 28.

Why 28: the model forecasts days c+1 .. c+28 from a cutoff c in one shot (direct strategy).
If every sales input of day d is at least 28 days old, then for any d <= c + 28 the inputs are
<= c, so the same feature definition is valid for every horizon. No recursion is needed and no
forecast error is fed back into later inputs.

Covariates assumed known in advance (stated in the spec): the calendar, SNAP days, events and
the weekly shelf price (planned prices).

Feature list (``FEATURES``):
    sales:     lag_28, lag_35, lag_42, lag_49, lag_56
               mean_7, mean_28, mean_56, std_28   (windows ending at d - 28)
               sale_share_28                      (share of sale days, window ending at d - 28)
    item:      age (days since the item's first sale), item_id, dept_id (categorical)
    price:     sell_price, price_rel_28 (price / mean price over the 28 days before d),
               price_change_7 (price / price 7 days earlier)
    calendar:  wday, month, mday, snap, event (categorical code of event_type_1)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas.core.groupby import SeriesGroupBy

LAG = 28
SALES_LAGS: tuple[int, ...] = (28, 35, 42, 49, 56)
SALES_WINDOWS: tuple[int, ...] = (7, 28, 56)
CATEGORICAL: tuple[str, ...] = ("item_id", "dept_id", "event")
FEATURES: tuple[str, ...] = (
    *(f"lag_{k}" for k in SALES_LAGS),
    *(f"mean_{w}" for w in SALES_WINDOWS),
    "std_28",
    "sale_share_28",
    "age",
    "item_id",
    "dept_id",
    "sell_price",
    "price_rel_28",
    "price_change_7",
    "wday",
    "month",
    "mday",
    "snap",
    "event",
)
EVENT_TYPES: tuple[str, ...] = ("none", "Cultural", "National", "Religious", "Sporting")


def _by_item(frame: pd.DataFrame, column: str) -> SeriesGroupBy:
    return frame.groupby("item_id", sort=False, observed=True)[column]


def build_daily_features(
    frame: pd.DataFrame, *, items: Sequence[str] | None = None, depts: Sequence[str] | None = None
) -> pd.DataFrame:
    """Add ``FEATURES`` to a long frame with one row per item-day.

    ``frame`` needs item_id, dept_id, d_num, date, sales (NaN where unknown, e.g. future days),
    sell_price, wday, month, snap, event_type_1, sorted or not. ``items``/``depts`` fix the
    categorical levels so training and prediction frames encode identically.
    """
    df = frame.sort_values(["item_id", "d_num"]).reset_index(drop=True).copy()
    shifted = _by_item(df, "sales").shift(LAG)
    df["_shifted"] = shifted
    df["_sold"] = (shifted > 0).astype(float).where(shifted.notna())
    for k in SALES_LAGS:
        df[f"lag_{k}"] = shifted if k == LAG else _by_item(df, "_shifted").shift(k - LAG)
    rolled = _by_item(df, "_shifted")
    for w in SALES_WINDOWS:
        df[f"mean_{w}"] = rolled.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
    df["std_28"] = rolled.transform(lambda s: s.rolling(28, min_periods=2).std())
    df["sale_share_28"] = _by_item(df, "_sold").transform(
        lambda s: s.rolling(28, min_periods=1).mean()
    )

    first_d = df.groupby("item_id", observed=True)["d_num"].transform("min")
    df["age"] = (df["d_num"] - first_d).astype(float)

    price = df["sell_price"].astype(float)
    df["_price"] = price
    past_price = _by_item(df, "_price").transform(
        lambda s: s.shift(1).rolling(28, min_periods=1).mean()
    )
    df["price_rel_28"] = price / past_price
    df["price_change_7"] = price / _by_item(df, "_price").shift(7)

    dates = pd.to_datetime(df["date"])
    df["mday"] = dates.dt.day.astype(float)
    df["wday"] = df["wday"].astype(float)
    df["month"] = df["month"].astype(float)
    df["snap"] = df["snap"].astype(float)
    df["event"] = pd.Categorical(df["event_type_1"].fillna("none"), categories=EVENT_TYPES)
    df["item_id"] = pd.Categorical(
        df["item_id"].astype(str), categories=sorted(items) if items is not None else None
    )
    df["dept_id"] = pd.Categorical(
        df["dept_id"].astype(str), categories=sorted(depts) if depts is not None else None
    )
    return df.drop(columns=["_shifted", "_sold", "_price"])


def training_rows(
    features: pd.DataFrame,
    *,
    cutoff_d: int,
    first_d: int | None = None,
) -> pd.DataFrame:
    """Rows usable for training at ``cutoff_d``: target day <= cutoff and target observed."""
    mask = (features["d_num"] <= cutoff_d) & features["sales"].notna()
    if first_d is not None:
        mask &= features["d_num"] >= first_d
    rows = features[mask]
    if len(rows) and int(rows["d_num"].max()) > cutoff_d:  # defensive; cannot happen by mask
        raise AssertionError("training rows beyond the cutoff")
    return rows


def with_future_rows(
    history: pd.DataFrame, covariates: pd.DataFrame, *, origin_d: int, horizon: int
) -> pd.DataFrame:
    """History up to ``origin_d`` plus covariate-only rows for origin+1 .. origin+horizon.

    Future sales are NaN, so no target value can enter any feature, whatever the definition.
    """
    future = covariates[
        covariates["d_num"].between(origin_d + 1, origin_d + horizon)
        & covariates["item_id"].isin(history["item_id"].unique())
    ].copy()
    future["sales"] = np.nan
    past = history[history["d_num"] <= origin_d]
    return pd.concat([past, future[past.columns]], ignore_index=True)
