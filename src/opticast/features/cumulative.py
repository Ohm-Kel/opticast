"""Features and target for the direct P-day (protection-period) model.

One row per item and origin day s. The target is the total demand over the protection period,
    y_P(s) = sales(s+1) + ... + sales(s+P),
which is what an order-up-to level must cover. It is modelled directly, because quantiles are
not additive: the 0.9-quantile of a 10-day total is not the sum of ten daily 0.9-quantiles.

Leakage rules (docs/SPEC.md):
- every sales-based feature of origin s uses sales on days <= s only (s itself is known at the
  end of the review day);
- a training row at cutoff c needs s + P <= c, because its target reaches day s + P;
- a target is defined only when all P days are observed (otherwise NaN, never a partial sum).

Covariates known in advance: the calendar (SNAP days and events inside the target window are
counted from the published calendar) and the shelf price on the origin day. Future prices are
not used.

Feature list (``PERIOD_FEATURES``):
    sales:    sales_0 (day s), sum_7, mean_28, mean_56, mean_182, std_28, sale_share_28,
              sum_last_p (total of the last P days), sum_p_last_year (the same P-day window
              364 days earlier), days_since_sale
    item:     age, item_id, dept_id
    price:    sell_price, price_rel_28, price_change_7 (all at day s)
    calendar: origin_wday, target_month, snap_days, event_days (inside s+1 .. s+P)
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from pandas.core.groupby import SeriesGroupBy

PERIOD_FEATURES: tuple[str, ...] = (
    "sales_0",
    "sum_7",
    "mean_28",
    "mean_56",
    "mean_182",
    "std_28",
    "sale_share_28",
    "sum_last_p",
    "sum_p_last_year",
    "days_since_sale",
    "age",
    "item_id",
    "dept_id",
    "sell_price",
    "price_rel_28",
    "price_change_7",
    "origin_wday",
    "target_month",
    "snap_days",
    "event_days",
)
YEAR = 364  # 52 weeks: keeps the weekday aligned
LOOKBACK = YEAR + 182  # oldest past day any feature can reach, relative to the origin
DAYS_SINCE_CAP = 182  # days_since_sale and age are capped so truncated frames agree


def _by_item(frame: pd.DataFrame, column: str) -> SeriesGroupBy:
    return frame.groupby("item_id", sort=False, observed=True)[column]


def _forward_sum(group: SeriesGroupBy, p: int) -> pd.Series:
    """At row s: sum over rows s+1 .. s+P, NaN unless all P values are present."""
    return group.transform(lambda s: s.rolling(p, min_periods=p).sum().shift(-p))


def build_period_features(
    frame: pd.DataFrame,
    protection_period: int,
    *,
    items: Sequence[str] | None = None,
    depts: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Add ``PERIOD_FEATURES`` and the target ``y`` to a long item-day frame.

    ``frame`` needs item_id, dept_id, d_num, date, sales (NaN for days not yet observed),
    sell_price, wday, month, snap, event_type_1, with consecutive days per item. Rows after
    the origin carry calendar values only; they are needed for the window counts.
    """
    p = int(protection_period)
    if p < 1:
        raise ValueError(f"protection_period must be >= 1, got {p}")
    df = frame.sort_values(["item_id", "d_num"]).reset_index(drop=True).copy()
    sales = _by_item(df, "sales")

    df["y"] = _forward_sum(sales, p)
    df["sales_0"] = df["sales"].astype(float)
    df["sum_7"] = sales.transform(lambda s: s.rolling(7, min_periods=7).sum())
    for w in (28, 56, 182):
        df[f"mean_{w}"] = sales.transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
    df["std_28"] = sales.transform(lambda s: s.rolling(28, min_periods=2).std())
    df["_sold"] = (df["sales"] > 0).astype(float).where(df["sales"].notna())
    df["sale_share_28"] = _by_item(df, "_sold").transform(
        lambda s: s.rolling(28, min_periods=1).mean()
    )
    df["sum_last_p"] = sales.transform(lambda s: s.rolling(p, min_periods=p).sum())
    # Same P-day window one year earlier: days s-364+1 .. s-364+P, all <= s because P < 364.
    df["sum_p_last_year"] = _by_item(df, "y").shift(YEAR)

    # Capped so that a frame truncated at LOOKBACK days gives the same value as full history.
    sale_day = df["d_num"].where(df["sales"] > 0)
    df["_last_sale"] = sale_day.groupby(df["item_id"], sort=False, observed=True).ffill()
    since = (df["d_num"] - df["_last_sale"]).clip(upper=DAYS_SINCE_CAP).fillna(DAYS_SINCE_CAP)
    df["days_since_sale"] = since.where(df["sales"].notna())

    first_d = df.groupby("item_id", observed=True)["d_num"].transform("min")
    df["age"] = (df["d_num"] - first_d).clip(upper=LOOKBACK).astype(float)

    price = df["sell_price"].astype(float)
    df["_price"] = price
    past_price = _by_item(df, "_price").transform(
        lambda s: s.shift(1).rolling(28, min_periods=1).mean()
    )
    df["price_rel_28"] = price / past_price
    df["price_change_7"] = price / _by_item(df, "_price").shift(7)

    df["origin_wday"] = df["wday"].astype(float)
    df["target_month"] = _by_item(df, "month").shift(-1).astype(float)
    df["_snap"] = df["snap"].astype(float)
    df["_event"] = df["event_type_1"].notna().astype(float)
    df["snap_days"] = _forward_sum(_by_item(df, "_snap"), p)
    df["event_days"] = _forward_sum(_by_item(df, "_event"), p)

    df["item_id"] = pd.Categorical(
        df["item_id"].astype(str), categories=sorted(items) if items is not None else None
    )
    df["dept_id"] = pd.Categorical(
        df["dept_id"].astype(str), categories=sorted(depts) if depts is not None else None
    )
    df["P"] = p
    return df.drop(columns=["_sold", "_last_sale", "_price", "_snap", "_event"])


def period_training_rows(
    features: pd.DataFrame,
    *,
    cutoff_d: int,
    protection_period: int,
    first_origin_d: int | None = None,
) -> pd.DataFrame:
    """Rows usable for training at ``cutoff_d``: origin s with s + P <= cutoff and y observed."""
    mask = (features["d_num"] + protection_period <= cutoff_d) & features["y"].notna()
    if first_origin_d is not None:
        mask &= features["d_num"] >= first_origin_d
    rows = features[mask]
    if len(rows) and int(rows["d_num"].max()) + protection_period > cutoff_d:
        raise AssertionError("a training target reaches past the cutoff")
    return rows


def with_calendar_rows(
    history: pd.DataFrame, covariates: pd.DataFrame, *, origin_d: int, protection_period: int
) -> pd.DataFrame:
    """History up to ``origin_d`` plus calendar-only rows for origin+1 .. origin+P.

    Future sales are NaN, so they cannot enter any feature or any target.
    """
    future = covariates[
        covariates["d_num"].between(origin_d + 1, origin_d + protection_period)
        & covariates["item_id"].isin(history["item_id"].unique())
    ].copy()
    future["sales"] = np.nan
    past = history[history["d_num"] <= origin_d]
    return pd.concat([past, future[past.columns]], ignore_index=True)
