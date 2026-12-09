"""EDA stage: read data up to d_1829 only, compute statistics, write figures and a report.

Every number in ``reports/eda/eda.md`` is computed here and written by code; nothing in the
report is typed by hand (CLAUDE.md rule).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from opticast.config import BacktestConfig, DataConfig, EdaConfig
from opticast.data.loader import load_eda_sales
from opticast.eda import figures
from opticast.eda.decompose import mstl_decompose, usable_periods, variance_shares
from opticast.eda.demand_class import CLASSES, classify_items
from opticast.eda.zero_runs import ZeroRunRule, agreement_table, compare_rules, flag_zero_runs
from opticast.utils.logging import get_logger

log = get_logger(__name__)


@dataclass(frozen=True)
class EdaResult:
    """Paths and the summary written by one EDA run."""

    summary: dict[str, Any]
    report_file: Path
    figure_files: list[Path]
    classes: pd.DataFrame


def store_daily(sales: pd.DataFrame) -> pd.DataFrame:
    """Store-level units per day (sum over items)."""
    daily = sales.groupby("date", as_index=False).agg(units=("sales", "sum"))
    daily["date"] = pd.to_datetime(daily["date"])
    return daily.sort_values("date").reset_index(drop=True)


def calendar_effects(sales: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Mean daily store units without/with SNAP and with any named event."""
    day = sales.groupby("date").agg(
        units=("sales", "sum"),
        snap=("snap", "max"),
        event=("event_name_1", lambda s: s.notna().any()),
    )
    effects: dict[str, tuple[float, float]] = {}
    for label, flag in (("SNAP day", day["snap"] == 1), ("Event day", day["event"])):
        if flag.any() and (~flag).any():
            effects[label] = (
                float(day.loc[~flag, "units"].mean()),
                float(day.loc[flag, "units"].mean()),
            )
    return effects


def price_response(sales: pd.DataFrame, n_bins: int = 8) -> pd.DataFrame:
    """Relative weekly units by relative-price bin, pooled over items.

    Each item's weekly price and units are divided by that item's own median weekly price and
    mean weekly units, so items of different size and price level can be pooled. This is a
    descriptive association, not a causal price elasticity (prices move with promotions and
    seasons).
    """
    weekly = (
        sales.dropna(subset=["sell_price"])
        .groupby(["item_id", "wm_yr_wk"], as_index=False)
        .agg(units=("sales", "sum"), price=("sell_price", "mean"))
    )
    weekly["price_rel"] = weekly["price"] / weekly.groupby("item_id")["price"].transform("median")
    mean_units = weekly.groupby("item_id")["units"].transform("mean")
    weekly = weekly[mean_units > 0]
    weekly["units_rel"] = weekly["units"] / mean_units[mean_units > 0]
    lo, hi = weekly["price_rel"].quantile([0.02, 0.98])
    clipped = weekly[weekly["price_rel"].between(lo, hi)]
    if clipped.empty or lo == hi:
        return pd.DataFrame(columns=["price_mid", "units_rel", "n"])
    bins = pd.cut(
        clipped["price_rel"],
        bins=[float(v) for v in np.linspace(lo, hi, n_bins + 1)],
        include_lowest=True,
    )
    binned = (
        clipped.groupby(bins, observed=True)
        .agg(units_rel=("units_rel", "mean"), n=("units_rel", "size"))
        .reset_index()
    )
    binned["price_mid"] = [interval.mid for interval in binned["price_rel"]]
    return binned[["price_mid", "units_rel", "n"]]


def _md_table(df: pd.DataFrame) -> str:
    header = "| " + " | ".join(df.columns) + " |"
    rule = "| " + " | ".join("---" for _ in df.columns) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, rule, *body])


def _zero_run_analysis(
    sales: pd.DataFrame, classes: pd.DataFrame, cfg: EdaConfig, *, cutoff: int, local_dir: Path
) -> dict[str, Any]:
    """Compare the three zero-run rules; write item-level examples to a local-only folder."""
    base = cfg.zero_run_rule
    min_history = int(base.get("min_history", 14))
    prior_a = float(base.get("prior_a", 1.0))
    prior_b = float(base.get("prior_b", 1.0))

    def make(name: str, alpha: float, lookback: int = 28) -> ZeroRunRule:
        return ZeroRunRule(
            name,
            alpha=alpha,
            lookback=lookback,
            min_history=min_history,
            prior_a=prior_a,
            prior_b=prior_b,
        )

    rules = [ZeroRunRule("global", alpha=a) for a in cfg.comparison_alphas]
    rules += [
        make(name, a, w)
        for name in ("poisson", "occurrence")
        for w in cfg.comparison_lookbacks
        for a in cfg.comparison_alphas
    ]
    comparison = compare_rules(sales, classes, rules, cutoff_d=cutoff)

    pct = lambda v: f"{v:.2%}"  # noqa: E731
    shown = comparison.assign(
        retrospective=comparison["flagged_day_share"].map(pct),
        prospective=comparison["prospective_day_share"].map(pct),
        item_weeks=comparison["flagged_week_share"].map(pct),
        median_run=comparison["median_flagged_run_length"].map(lambda v: f"{v:.0f}"),
    )[
        [
            "label",
            "retrospective",
            "prospective",
            "item_weeks",
            "items_with_flags",
            "flagged_runs",
            "median_run",
        ]
    ]
    class_cols = [c for c in comparison.columns if c.startswith("share_")]
    by_class = comparison[["label", *class_cols]].copy()
    for column in class_cols:
        by_class[column] = by_class[column].map(pct)
    by_class.columns = ["label", *[c.removeprefix("share_") for c in class_cols]]

    default = {name: make(name, 0.01) for name in ("global", "poisson", "occurrence")}
    runs = agreement_table(sales, default, cutoff_d=cutoff, min_length=2)
    flags = runs[["flag_global", "flag_poisson", "flag_occurrence"]]
    runs["category"] = flags.apply(
        lambda r: "+".join(n.removeprefix("flag_") for n, v in r.items() if v) or "none", axis=1
    )
    agreement = (
        runs.groupby("category")
        .agg(runs=("run_length", "size"), median_length=("run_length", "median"))
        .reset_index()
        .sort_values("runs", ascending=False)
    )

    sensitivity = make(str(base["rule"]), float(base["alpha"]), int(base["lookback"]))
    flagged = flag_zero_runs(sales, sensitivity, cutoff_d=cutoff)
    weeks = flagged.groupby(["item_id", "wm_yr_wk"])["sensitivity_week_mask"].first()

    # Item-level examples stay local (licence, ADR 0006): data/ is git-ignored.
    local_dir.mkdir(parents=True, exist_ok=True)
    picks = [
        group.sample(min(len(group), cfg.examples_per_category), random_state=0)
        for _, group in runs.groupby("category")
    ]
    examples = pd.concat(picks).reset_index(drop=True) if picks else runs.head(0)
    examples.to_csv(local_dir / "zero_run_examples.csv", index=False)
    comparison.to_csv(local_dir / "zero_run_comparison.csv", index=False)
    if not examples.empty:
        figures.plot_run_examples(sales, examples, local_dir / "zero_run_examples.png")

    return {
        "comparison": comparison.to_dict(orient="records"),
        "comparison_md": _md_table(shown),
        "class_md": _md_table(by_class),
        "agreement_md": _md_table(agreement),
        "sensitivity_label": sensitivity.label,
        "sensitivity_week_share": float(weeks.mean()),
    }


def _format_report(summary: dict[str, Any]) -> str:
    s = summary
    class_rows = "\n".join(
        f"| {name} | {s['class_counts'].get(name, 0)} | "
        f"{s['class_counts'].get(name, 0) / s['items'] * 100:.1f}% |"
        for name in CLASSES
    )
    effect_rows = "\n".join(
        f"| {label} | {without:,.1f} | {with_:,.1f} | {(with_ / without - 1) * 100:+.1f}% |"
        for label, (without, with_) in s["calendar_effects"].items()
    )
    shares = s["decomposition"]["variance_shares"]
    share_rows = "\n".join(f"| {k.replace('_', ' ')} | {v * 100:.1f}% |" for k, v in shares.items())
    return f"""# Exploratory data analysis

Generated by `opticast eda` on {s['generated_at']}. Data: store {s['store_id']}, category
{s['cat_id']}, days d_1 to d_{s['eda_max_d']} ({s['first_date']} to {s['last_date']}).
No day after d_{s['eda_max_d']} (the day before fold F1) was read.
Source data content hash: `{s['data_content_sha256']}`.

## Size

| Measure | Value |
| --- | --- |
| Items with history by d_{s['eda_max_d']} | {s['items']:,} |
| Item-days | {s['rows']:,} |
| Share of zero-sales item-days | {s['zero_share'] * 100:.1f}% |
| Median zero share per item | {s['median_item_zero_share'] * 100:.1f}% |

## Demand classes (Syntetos-Boylan, ADI {s['adi_cutoff']}, CV² {s['cv2_cutoff']})

| Class | Items | Share |
| --- | --- | --- |
{class_rows}

These shares motivate H3 (larger gains for intermittent and lumpy items); they do not test it.
H3 is answered only by the inventory simulation on the test fold.

![Demand classes](figures/demand_classes.png)

## Calendar effects on store units (descriptive)

| Effect | Mean units without | Mean units with | Difference |
| --- | --- | --- | --- |
{effect_rows}

![Calendar effects](figures/snap_events.png)
![Weekly pattern](figures/weekday_profile.png)

## Decomposition (MSTL, periods {s['decomposition']['periods']})

Share of detrended variance per component:

| Component | Share |
| --- | --- |
{share_rows}

![Store total](figures/store_total.png)
![MSTL](figures/mstl.png)

## Anomalous zero-sales runs (suspected stockouts; sensitivity analysis only)

M5 has no inventory data, so no rule below can be validated as a stockout detector, and
none is chosen for the share of days it flags. A zero run is flagged when it is improbable
given the item's behaviour, assuming independent days (a heuristic). Flags are used only in
a sensitivity analysis that masks flagged item-weeks; the primary analysis is unchanged.

- **global**: zero rate over the whole training window (reference; uses days after the run
  starts, so it is not available at detection time).
- **poisson**: mean daily units over the W days before the run (mixes frequency and volume).
- **occurrence**: smoothed share of sale days over the W days before the run (frequency only).

Retrospective share: whole runs whose final length reaches k*. Prospective share: only the
days from the k*-th zero on, i.e. what a real-time monitor could have raised.

{s['zero_runs']['comparison_md']}

Flagged-day share by demand class:

{s['zero_runs']['class_md']}

Agreement between the three rules (W = 28, alpha = 0.01) on zero runs of 2+ days:

{s['zero_runs']['agreement_md']}

Sensitivity specification used later: **{s['zero_runs']['sensitivity_label']}**, chosen
because sale frequency, not volume, determines how unusual a zero run is. With it,
{s['zero_runs']['sensitivity_week_share']:.2%} of item-weeks would be masked.

## Price and units (descriptive, not causal)

![Price response](figures/price_response.png)
![Zero share](figures/zero_share.png)
"""


def run_eda(
    data_config: DataConfig,
    backtest_config: BacktestConfig,
    eda_config: EdaConfig,
    *,
    output_dir: Path | None = None,
    class_file: Path | None = None,
) -> EdaResult:
    """Run the full EDA stage and write figures, ``eda.md``, ``summary.json`` and the
    demand-class table."""
    out = output_dir or eda_config.output_dir
    fig_dir = out / "figures"
    cutoff = backtest_config.eda_max_d
    sales = load_eda_sales(data_config=data_config, backtest_config=backtest_config)
    if sales.empty:
        raise ValueError("No sales found up to the EDA boundary; run `make data` first.")
    sales["date"] = pd.to_datetime(sales["date"])
    log.info("eda.start", extra={"rows": len(sales), "eda_max_d": cutoff})

    daily = store_daily(sales)
    periods = usable_periods(len(daily), eda_config.periods)
    decomposition = mstl_decompose(daily["units"].to_numpy(), periods)
    classes = classify_items(
        sales, cutoff_d=cutoff, adi_cutoff=eda_config.adi_cutoff, cv2_cutoff=eda_config.cv2_cutoff
    )
    zero_runs = _zero_run_analysis(
        sales,
        classes,
        eda_config,
        cutoff=cutoff,
        local_dir=data_config.paths.processed_dir / "eda_local",
    )
    effects = calendar_effects(sales)
    binned = price_response(sales)

    figure_files = [
        figures.plot_store_total(daily, fig_dir / "store_total.png"),
        figures.plot_decomposition(daily["date"], decomposition, fig_dir / "mstl.png"),
        figures.plot_weekday_profile(sales, fig_dir / "weekday_profile.png"),
        figures.plot_snap_events(effects, fig_dir / "snap_events.png"),
        figures.plot_price_response(binned, fig_dir / "price_response.png"),
        figures.plot_zero_share(classes, fig_dir / "zero_share.png"),
        figures.plot_demand_classes(
            classes,
            fig_dir / "demand_classes.png",
            adi_cutoff=eda_config.adi_cutoff,
            cv2_cutoff=eda_config.cv2_cutoff,
        ),
    ]

    manifest_path = data_config.paths.manifest_file
    content_hash = (
        json.loads(manifest_path.read_text())["processed_content_sha256"]
        if manifest_path.is_file()
        else "unknown"
    )
    summary: dict[str, Any] = {
        "generated_at": datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "store_id": data_config.store_id,
        "cat_id": data_config.cat_id,
        "eda_max_d": cutoff,
        "first_date": str(sales["date"].min().date()),
        "last_date": str(sales["date"].max().date()),
        "data_content_sha256": content_hash,
        "items": int(sales["item_id"].nunique()),
        "rows": len(sales),
        "zero_share": float((sales["sales"] == 0).mean()),
        "median_item_zero_share": float(classes["zero_share"].median()),
        "adi_cutoff": eda_config.adi_cutoff,
        "cv2_cutoff": eda_config.cv2_cutoff,
        "class_counts": {k: int(v) for k, v in classes["demand_class"].value_counts().items()},
        "calendar_effects": effects,
        "decomposition": {"periods": periods, "variance_shares": variance_shares(decomposition)},
        "zero_runs": zero_runs,
    }

    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    report_file = out / "eda.md"
    report_file.write_text(_format_report(summary), encoding="utf-8")
    target = class_file or data_config.paths.processed_dir / "demand_class.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    classes.to_parquet(target, index=False)
    log.info("eda.done", extra={"report": str(report_file), "classes": summary["class_counts"]})
    return EdaResult(
        summary=summary, report_file=report_file, figure_files=figure_files, classes=classes
    )
