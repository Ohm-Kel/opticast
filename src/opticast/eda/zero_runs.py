"""Anomalous zero-sales runs (suspected stockouts), for sensitivity analysis only.

Observed sales are censored by availability: a zero may mean "no stock", not "no demand".
M5 has no inventory data, so no rule here can be validated as a stockout detector. These
rules only mark zero runs that are *unusual given the item's recent behaviour*; the primary
analysis never uses them, and the sensitivity analysis masks (never deletes) flagged
item-weeks so the calendar stays continuous.

A zero run is a maximal block of consecutive zero-sales days for one item, starting at day s.
Every rule turns some estimate of "how likely is a zero day" into a run-length threshold k*:
the run is anomalous once its length reaches k*. Probabilities assume independent days,
which real demand violates; k* is a heuristic cut-off, not a calibrated test.

Rules (alpha = probability threshold, W = lookback in days):

1. ``global``      p0 = item's zero rate over the whole training window (up to the cutoff).
                   P(run of k zeros) = p0^k.  Reference only: p0 uses days after s, so it is
                   NOT available at detection time.
2. ``poisson``     lambda = mean daily units over days [s-W, s-1].
                   P(run of k zeros) = exp(-lambda * k)  ->  k* = floor(-ln(alpha) / lambda) + 1.
                   Uses volume: 14 units once a week and 2 units every day both give lambda = 2.
3. ``occurrence``  q = (positive days in [s-W, s-1] + a) / (days + a + b), Beta(a, b) smoothing.
                   P(run of k zeros) = (1 - q)^k  ->  k* = floor(ln(alpha) / ln(1 - q)) + 1.
                   Uses frequency only, which is what determines how often zeros occur.

Smoothing keeps q strictly inside (0, 1), so k* is always finite and at least 1.
A run is judged only if at least ``min_history`` days precede it (else k* = inf).

Two flag types, kept separate:
- retrospective: the whole run is flagged if its final observed length reaches k*. Uses the
  run's eventual length, so it suits masking historical data in a sensitivity analysis.
- prospective: day t of a run is flagged only from the k*-th zero day on. Uses only days up to
  t, so it is what a real-time monitor could have raised. Parameters come from days before s
  in both cases (no look-ahead into the run).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

RULES: tuple[str, ...] = ("global", "poisson", "occurrence")


@dataclass(frozen=True)
class ZeroRunRule:
    """One rule specification."""

    name: str
    alpha: float = 0.01
    lookback: int = 28
    min_history: int = 14
    prior_a: float = 1.0
    prior_b: float = 1.0

    def __post_init__(self) -> None:
        if self.name not in RULES:
            raise ValueError(f"Unknown rule {self.name!r}; choose from {RULES}.")
        if not 0.0 < self.alpha < 1.0:
            raise ValueError(f"alpha must be in (0, 1), got {self.alpha}")
        if self.lookback < 1 or self.min_history < 0:
            raise ValueError("lookback must be >= 1 and min_history >= 0.")
        if self.prior_a <= 0 or self.prior_b <= 0:
            raise ValueError("Beta prior parameters must be positive.")

    @property
    def label(self) -> str:
        if self.name == "global":
            return f"global (alpha={self.alpha:g})"
        return f"{self.name} (W={self.lookback}, alpha={self.alpha:g})"


def k_from_zero_probability(p_zero: np.ndarray, alpha: float) -> np.ndarray:
    """Smallest run length k with p_zero**k < alpha; 1 when p_zero == 0, inf when 1."""
    p = np.asarray(p_zero, dtype=float)
    k = np.full(p.shape, np.inf)
    inside = (p > 0) & (p < 1)
    k[inside] = np.floor(np.log(alpha) / np.log(p[inside])) + 1
    k[p == 0] = 1.0
    return k


def k_from_poisson_rate(rate: np.ndarray, alpha: float) -> np.ndarray:
    """Smallest k with exp(-rate * k) < alpha; inf when the rate is 0."""
    lam = np.asarray(rate, dtype=float)
    k = np.full(lam.shape, np.inf)
    positive = lam > 0
    k[positive] = np.floor(-np.log(alpha) / lam[positive]) + 1
    return k


def annotate_runs(sales: pd.DataFrame, lookbacks: tuple[int, ...] = (28,)) -> pd.DataFrame:
    """Sort by item and day and add run columns plus pre-run lookback statistics.

    Adds ``is_zero``, ``run_id``, ``run_length``, ``pos_in_run`` (1-based for zero days,
    0 on sale days), ``run_start_d`` and, per lookback W, ``prev_n_W``, ``prev_units_W`` and
    ``prev_pos_W`` measured over the W days *before the run starts*.
    """
    df = sales.sort_values(["item_id", "d_num"]).reset_index(drop=True)
    is_zero = df["sales"].eq(0)
    new_run = is_zero.ne(is_zero.shift()) | df["item_id"].ne(df["item_id"].shift())
    df["is_zero"] = is_zero
    df["run_id"] = new_run.cumsum()
    runs = df.groupby("run_id")
    df["run_length"] = runs["sales"].transform("size").where(is_zero, 0)
    df["pos_in_run"] = (runs.cumcount() + 1).where(is_zero, 0)
    df["run_start_d"] = runs["d_num"].transform("first")

    by_item = df.groupby("item_id")
    position = by_item.cumcount()  # number of earlier days of this item
    cum_units = by_item["sales"].cumsum()
    cum_pos = df["sales"].gt(0).astype(int).groupby(df["item_id"]).cumsum()
    for w in lookbacks:
        # Totals over the w days strictly before each row, from cumulative sums.
        units_before = cum_units.groupby(df["item_id"]).shift(1, fill_value=0)
        units_before_w = cum_units.groupby(df["item_id"]).shift(w + 1, fill_value=0)
        pos_before = cum_pos.groupby(df["item_id"]).shift(1, fill_value=0)
        pos_before_w = cum_pos.groupby(df["item_id"]).shift(w + 1, fill_value=0)
        row_stats = pd.DataFrame(
            {
                "n": np.minimum(position, w),
                "units": units_before - units_before_w,
                "pos": pos_before - pos_before_w,
            }
        )
        # Every day of a run takes the statistics measured just before the run's first day.
        first = row_stats.groupby(df["run_id"]).transform("first")
        df[f"prev_n_{w}"] = first["n"].astype(int)
        df[f"prev_units_{w}"] = first["units"].astype(float)
        df[f"prev_pos_{w}"] = first["pos"].astype(int)
    return df


def run_threshold(df: pd.DataFrame, rule: ZeroRunRule, *, cutoff_d: int) -> np.ndarray:
    """k* for every row under ``rule``; ``df`` must come from ``annotate_runs``."""
    if rule.name == "global":
        window = df["d_num"] <= cutoff_d
        p0 = df.loc[window, "is_zero"].groupby(df.loc[window, "item_id"]).mean()
        return k_from_zero_probability(df["item_id"].map(p0).fillna(1.0).to_numpy(), rule.alpha)
    w = rule.lookback
    n = df[f"prev_n_{w}"].to_numpy(dtype=float)
    if rule.name == "poisson":
        rate = np.divide(df[f"prev_units_{w}"].to_numpy(), n, out=np.zeros_like(n), where=n > 0)
        k = k_from_poisson_rate(rate, rule.alpha)
    else:
        q = (df[f"prev_pos_{w}"].to_numpy() + rule.prior_a) / (n + rule.prior_a + rule.prior_b)
        k = k_from_zero_probability(1.0 - q, rule.alpha)
    k[n < rule.min_history] = np.inf
    return k


def flag_zero_runs(sales: pd.DataFrame, rule: ZeroRunRule, *, cutoff_d: int) -> pd.DataFrame:
    """Return ``sales`` (same rows, sorted by item and day) with ``k_threshold``,
    ``anomalous_zero_run`` (retrospective), ``anomalous_zero_run_prospective`` and
    ``sensitivity_week_mask`` (item-week contains a retrospective flag)."""
    df = annotate_runs(sales, lookbacks=(rule.lookback,))
    k = run_threshold(df, rule, cutoff_d=cutoff_d)
    df["k_threshold"] = k
    df["anomalous_zero_run"] = df["is_zero"] & (df["run_length"] >= k)
    df["anomalous_zero_run_prospective"] = df["is_zero"] & (df["pos_in_run"] >= k)
    df["sensitivity_week_mask"] = df.groupby(["item_id", "wm_yr_wk"])[
        "anomalous_zero_run"
    ].transform("any")
    return df


def compare_rules(
    sales: pd.DataFrame, classes: pd.DataFrame, rules: list[ZeroRunRule], *, cutoff_d: int
) -> pd.DataFrame:
    """One row per rule: flagged shares, run lengths and flagged-day share per demand class."""
    lookbacks = tuple(sorted({r.lookback for r in rules if r.name != "global"} | {28}))
    annotated = annotate_runs(sales, lookbacks=lookbacks)
    class_map = classes.set_index("item_id")["demand_class"]
    item_class = annotated["item_id"].map(class_map)
    rows = []
    for rule in rules:
        k = run_threshold(annotated, rule, cutoff_d=cutoff_d)
        retro = annotated["is_zero"] & (annotated["run_length"] >= k)
        prosp = annotated["is_zero"] & (annotated["pos_in_run"] >= k)
        weeks = retro.groupby([annotated["item_id"], annotated["wm_yr_wk"]]).any()
        flagged_runs = annotated.loc[retro & (annotated["pos_in_run"] == 1), "run_length"]
        row: dict[str, object] = {
            "rule": rule.name,
            "lookback": None if rule.name == "global" else rule.lookback,
            "alpha": rule.alpha,
            "label": rule.label,
            "flagged_day_share": float(retro.mean()),
            "prospective_day_share": float(prosp.mean()),
            "flagged_week_share": float(weeks.mean()),
            "items_with_flags": int(retro.groupby(annotated["item_id"]).any().sum()),
            "flagged_runs": len(flagged_runs),
            "median_flagged_run_length": float(flagged_runs.median()) if len(flagged_runs) else 0.0,
        }
        for name, share in retro.groupby(item_class).mean().items():
            row[f"share_{name}"] = float(share)
        rows.append(row)
    return pd.DataFrame(rows)


def agreement_table(
    sales: pd.DataFrame, rules: dict[str, ZeroRunRule], *, cutoff_d: int, min_length: int = 1
) -> pd.DataFrame:
    """Per zero run (length >= min_length): its length, pre-run statistics and whether each
    named rule flags it retrospectively. Item-level output: keep it out of public reports."""
    lookbacks = tuple(sorted({r.lookback for r in rules.values()}))
    annotated = annotate_runs(sales, lookbacks=lookbacks)
    starts = annotated["is_zero"] & (annotated["pos_in_run"] == 1)
    table = annotated.loc[starts, ["item_id", "run_start_d", "run_length"]].copy()
    for name, rule in rules.items():
        k = run_threshold(annotated, rule, cutoff_d=cutoff_d)[starts.to_numpy()]
        table[f"k_{name}"] = k
        table[f"flag_{name}"] = table["run_length"].to_numpy() >= k
    w = lookbacks[0]
    n = annotated.loc[starts, f"prev_n_{w}"].to_numpy(dtype=float)
    table[f"prev_mean_units_{w}"] = np.divide(
        annotated.loc[starts, f"prev_units_{w}"].to_numpy(), n, out=np.zeros_like(n), where=n > 0
    )
    table[f"prev_sale_day_share_{w}"] = np.divide(
        annotated.loc[starts, f"prev_pos_{w}"].to_numpy(), n, out=np.zeros_like(n), where=n > 0
    )
    return table[table["run_length"] >= min_length].reset_index(drop=True)
