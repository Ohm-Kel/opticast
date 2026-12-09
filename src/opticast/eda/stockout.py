"""Heuristic flag for zero runs that are probably stockouts, not absent demand.

Observed sales are censored: Walmart sold zero units on a day the shelf was empty, so a
zero can mean "no stock" rather than "no demand". We cannot observe stock, so we flag runs
of zeros that would be very unlikely if the item's zero days were independent.

For an item with zero-sales rate p0 (estimated on the training window only):

    P(a given run of k consecutive zeros | independent days) = p0^k
    k* = smallest integer k with p0^k < threshold      (threshold = 0.01 by default)
       = floor(ln(threshold) / ln(p0)) + 1          for 0 < p0 < 1

    p0 = 0  -> k* = 1   (an item that never had a zero day: any zero is suspicious)
    p0 = 1  -> never flag

Examples: p0 = 0.05 -> k* = 2; p0 = 0.5 -> k* = 7; p0 = 0.8 -> k* = 21.

Limitations (stated in the data card): independence is false (demand is autocorrelated and
seasonal), and a delisted item or a genuine slump also produces long zero runs. The flag is
used only for a sensitivity analysis, never to change the main results.

Calendar continuity: flagged days are MASKED, never deleted. Deleting rows would break lag
features and weekly structure; instead, analyses exclude flagged item-weeks from aggregation
and training gives flagged days zero weight.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def run_length_threshold(p0: float, threshold: float = 0.01) -> float:
    """Smallest run length k with p0**k < threshold; ``inf`` when p0 == 1."""
    if not 0.0 < threshold < 1.0:
        raise ValueError(f"threshold must be in (0, 1), got {threshold}")
    if not 0.0 <= p0 <= 1.0:
        raise ValueError(f"p0 must be in [0, 1], got {p0}")
    if p0 == 0.0:
        return 1.0
    if p0 == 1.0:
        return math.inf
    return float(math.floor(math.log(threshold) / math.log(p0)) + 1)


def zero_rates(sales: pd.DataFrame, *, cutoff_d: int) -> pd.Series:
    """Zero-sales rate per item using days <= cutoff_d only (no look-ahead)."""
    window = sales.loc[sales["d_num"] <= cutoff_d]
    return (window["sales"] == 0).groupby(window["item_id"]).mean().rename("p0")


def flag_stockout_runs(
    sales: pd.DataFrame, *, cutoff_d: int, threshold: float = 0.01
) -> pd.DataFrame:
    """Add ``zero_run_length``, ``k_threshold``, ``possible_stockout`` and
    ``stockout_week_mask`` columns; row count and order are unchanged.

    ``sales`` must be sorted by item and day with one row per item-day (the processed table
    is). p0 comes from days <= cutoff_d; flags are applied to every row, so the same rule can
    mask later evaluation windows without re-estimating p0 on them.
    """
    df = sales.sort_values(["item_id", "d_num"]).copy()
    is_zero = df["sales"].eq(0)
    # A new run starts whenever the zero/non-zero state or the item changes.
    new_run = is_zero.ne(is_zero.shift()) | df["item_id"].ne(df["item_id"].shift())
    run_id = new_run.cumsum()
    run_length = is_zero.groupby(run_id).transform("size")
    df["zero_run_length"] = np.where(is_zero, run_length, 0)

    p0 = zero_rates(df, cutoff_d=cutoff_d)
    k_by_item = p0.map(lambda value: run_length_threshold(float(value), threshold))
    # Items with no history by the cutoff get no flags (k = inf).
    df["k_threshold"] = df["item_id"].map(k_by_item).fillna(math.inf)
    df["possible_stockout"] = is_zero & (df["zero_run_length"] >= df["k_threshold"])
    df["stockout_week_mask"] = df.groupby(["item_id", "wm_yr_wk"])["possible_stockout"].transform(
        "any"
    )
    return df
