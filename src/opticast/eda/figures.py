"""Static EDA figures (matplotlib, PNG).

Figures are written with the "Software" metadata removed, so the same data and library
versions give byte-identical files; that keeps regenerated figures from showing up as
spurious changes and lets a test check that the figure step is deterministic.
"""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend: CI, containers, no display

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from opticast.eda.demand_class import CLASSES

logging.getLogger("matplotlib").setLevel(logging.WARNING)  # silence category-unit INFO noise

_WEEK_ORDER = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_CLASS_COLOURS = {
    "smooth": "#2a6f97",
    "erratic": "#e09f3e",
    "intermittent": "#5a9367",
    "lumpy": "#9e2a2b",
}


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)
    return path


def plot_store_total(daily: pd.DataFrame, path: Path) -> Path:
    """Store-level daily units with a 28-day rolling mean. ``daily``: date, units."""
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(daily["date"], daily["units"], lw=0.5, color="#9aa5b1", label="Daily units")
    ax.plot(
        daily["date"],
        daily["units"].rolling(28, min_periods=1).mean(),
        lw=1.6,
        color="#1f3b57",
        label="28-day mean",
    )
    ax.set(title="CA_1 FOODS: daily units sold", ylabel="Units")
    ax.legend(frameon=False, loc="upper left")
    return _save(fig, path)


def plot_decomposition(dates: pd.Series, decomposition: pd.DataFrame, path: Path) -> Path:
    """One panel per MSTL component."""
    columns = list(decomposition.columns)
    fig, axes = plt.subplots(len(columns), 1, figsize=(10, 1.9 * len(columns)), sharex=True)
    for ax, column in zip(np.atleast_1d(axes), columns, strict=True):
        ax.plot(dates, decomposition[column], lw=0.6, color="#1f3b57")
        ax.set_ylabel(column.replace("_", " "), fontsize=9)
    np.atleast_1d(axes)[0].set_title("MSTL decomposition of daily store units")
    return _save(fig, path)


def plot_weekday_profile(sales: pd.DataFrame, path: Path) -> Path:
    """Mean store units by weekday, as an index (mean over weekdays = 1)."""
    daily = sales.groupby(["date", "weekday"], as_index=False)["sales"].sum()
    profile = daily.groupby("weekday")["sales"].mean().reindex(list(_WEEK_ORDER))
    index = profile / profile.mean()
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.bar(index.index.str[:3], index.to_numpy(), color="#2a6f97")
    ax.axhline(1.0, color="#555", lw=0.8, ls="--")
    ax.set(title="Weekly pattern (index, average weekday = 1)", ylabel="Index")
    return _save(fig, path)


def plot_snap_events(effects: dict[str, tuple[float, float]], path: Path) -> Path:
    """Mean daily store units without/with each calendar effect (SNAP, events)."""
    labels = list(effects)
    without = [effects[k][0] for k in labels]
    with_ = [effects[k][1] for k in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(x - 0.18, without, width=0.36, color="#9aa5b1", label="Without")
    ax.bar(x + 0.18, with_, width=0.36, color="#1f3b57", label="With")
    ax.set_xticks(x, labels)
    ax.set(title="Mean daily store units by calendar effect", ylabel="Units")
    ax.legend(frameon=False)
    return _save(fig, path)


def plot_price_response(binned: pd.DataFrame, path: Path) -> Path:
    """Mean relative weekly units by relative-price bin. ``binned``: price_bin, units_rel, n."""
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(binned["price_mid"], binned["units_rel"], marker="o", color="#1f3b57")
    ax.axhline(1.0, color="#555", lw=0.8, ls="--")
    ax.axvline(1.0, color="#555", lw=0.8, ls="--")
    ax.set(
        title="Weekly units vs price, both relative to the item's own median",
        xlabel="Relative price",
        ylabel="Relative weekly units",
    )
    return _save(fig, path)


def plot_zero_share(classes: pd.DataFrame, path: Path) -> Path:
    """Histogram of each item's share of zero-sales days."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    ax.hist(
        classes["zero_share"].dropna(),
        bins=[i / 20 for i in range(21)],
        color="#2a6f97",
        edgecolor="white",
    )
    ax.set(title="Share of zero-sales days per item", xlabel="Zero share", ylabel="Items")
    return _save(fig, path)


def plot_demand_classes(
    classes: pd.DataFrame, path: Path, *, adi_cutoff: float, cv2_cutoff: float
) -> Path:
    """ADI vs CV^2 scatter with the Syntetos-Boylan cut-offs."""
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for name in CLASSES:
        group = classes[classes["demand_class"] == name]
        ax.scatter(
            group["adi"],
            group["cv2"],
            s=8,
            alpha=0.6,
            color=_CLASS_COLOURS[name],
            label=f"{name} ({len(group)})",
        )
    ax.axvline(adi_cutoff, color="#555", lw=0.8, ls="--")
    ax.axhline(cv2_cutoff, color="#555", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set(
        title="Demand classes (Syntetos-Boylan)",
        xlabel="ADI (days, log scale)",
        ylabel="CV² of non-zero sizes",
    )
    ax.legend(frameon=False, fontsize=8, markerscale=2)
    return _save(fig, path)


def plot_run_examples(
    sales: pd.DataFrame, examples: pd.DataFrame, path: Path, window: int = 35
) -> Path:
    """Local-only figure: each example run with ``window`` days of context either side.

    Shows item-level sales, so it is written outside ``reports/`` (licence, ADR 0006).
    """
    n = max(len(examples), 1)
    fig, axes = plt.subplots(n, 1, figsize=(10, 1.8 * n), squeeze=False)
    for ax, (_, run) in zip(axes[:, 0], examples.iterrows(), strict=False):
        start, length = int(run["run_start_d"]), int(run["run_length"])
        item = sales[
            (sales["item_id"] == run["item_id"])
            & sales["d_num"].between(start - window, start + length + window)
        ]
        ax.bar(item["d_num"], item["sales"], width=1.0, color="#2a6f97")
        ax.axvspan(start - 0.5, start + length - 0.5, color="#9e2a2b", alpha=0.15)
        ax.set_title(f"{run['item_id']} | run {length} d | {run['category']}", fontsize=8)
        ax.tick_params(labelsize=7)
    return _save(fig, path)
