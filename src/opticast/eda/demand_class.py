"""Syntetos-Boylan-Croston demand classification (ADI / CV^2).

For each item, over its history up to a cutoff:

    ADI  = n_days / n_nonzero_days          average inter-demand interval, in days
    CV^2 = Var(nonzero sizes) / Mean(nonzero sizes)^2   (population variance, ddof = 0)

    smooth        ADI <  1.32 and CV^2 <  0.49
    erratic       ADI <  1.32 and CV^2 >= 0.49
    intermittent  ADI >= 1.32 and CV^2 <  0.49
    lumpy         ADI >= 1.32 and CV^2 >= 0.49

Why it matters here: H3 asks whether probabilistic ordering helps intermittent and lumpy
items most, so every result is split by these classes. The classes are computed once, on
data up to d_1829 (before F1), so the grouping can never leak information from any
evaluation window. Items first sold after the cutoff get the label ``new``.

ddof = 0 is used so an item with a single non-zero day gets CV^2 = 0 instead of NaN;
with ddof = 1 such items would need a separate rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CLASSES: tuple[str, ...] = ("smooth", "erratic", "intermittent", "lumpy")
NEW_ITEM = "new"


def demand_statistics(sales: pd.DataFrame, *, cutoff_d: int) -> pd.DataFrame:
    """Return ADI, CV^2, zero share and history length per item, using days <= cutoff_d.

    ``sales`` needs columns ``item_id``, ``d_num`` and ``sales`` and must start each
    item at its first sale (the processed table already does).
    """
    window = sales.loc[sales["d_num"] <= cutoff_d, ["item_id", "sales"]]
    grouped = window.groupby("item_id")["sales"]
    n_days = grouped.size()
    nonzero = window[window["sales"] > 0].groupby("item_id")["sales"]
    n_nonzero = nonzero.size().reindex(n_days.index, fill_value=0)
    mean_size = nonzero.mean().reindex(n_days.index)
    var_size = nonzero.var(ddof=0).reindex(n_days.index)
    stats = pd.DataFrame(
        {
            "n_days": n_days,
            "n_nonzero": n_nonzero,
            "adi": n_days.astype(float) / n_nonzero.astype(float).replace(0.0, np.nan),
            "cv2": var_size / mean_size**2,
            "zero_share": 1.0 - n_nonzero.astype(float) / n_days.astype(float),
            "mean_daily_sales": grouped.mean(),
        }
    )
    return stats


def classify(
    stats: pd.DataFrame, *, adi_cutoff: float = 1.32, cv2_cutoff: float = 0.49
) -> pd.Series:
    """Map ADI and CV^2 to one of the four demand classes (boundaries go to the upper class)."""
    high_adi = stats["adi"] >= adi_cutoff
    high_cv2 = stats["cv2"] >= cv2_cutoff
    labels = np.select(
        [~high_adi & ~high_cv2, ~high_adi & high_cv2, high_adi & ~high_cv2],
        ["smooth", "erratic", "intermittent"],
        default="lumpy",
    )
    return pd.Series(labels, index=stats.index, name="demand_class")


def classify_items(
    sales: pd.DataFrame, *, cutoff_d: int, adi_cutoff: float = 1.32, cv2_cutoff: float = 0.49
) -> pd.DataFrame:
    """Statistics and class for every item in ``sales``; items with no history by the
    cutoff are labelled ``new``."""
    stats = demand_statistics(sales, cutoff_d=cutoff_d)
    stats["demand_class"] = classify(stats, adi_cutoff=adi_cutoff, cv2_cutoff=cv2_cutoff)
    all_items = pd.Index(sorted(sales["item_id"].unique()), name="item_id")
    result = stats.reindex(all_items)
    result["demand_class"] = result["demand_class"].fillna(NEW_ITEM)
    result["cutoff_d"] = cutoff_d
    return result.reset_index()
