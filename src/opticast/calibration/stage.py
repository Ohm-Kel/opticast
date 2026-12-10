"""``opticast quantiles``: P-day quantile models, raw coverage, conformal decision, report.

Steps (docs/SPEC.md, Forecasting methodology: quantile specification, calibration and
count-data diagnostics):
1. Forecast on the calibration fold F0 and the validation folds F1-F3:
   - daily quantiles: Croston-SBA, empirical baseline, LightGBM daily (selected Tweedie power);
   - P-day quantiles: Croston-SBA, empirical baseline, LightGBM cumulative (direct model),
     for every P requested (P = 10 first).
2. Score raw quantiles on F1-F3: interval coverage (inclusive), degenerate-interval share,
   coverage of the rest, scaled pinball, randomised PIT for daily counts; one-sided hit rates
   for P-day totals.
3. Conformal decision per model and product: switched on when the raw F1-F3 mean coverage
   misses 80% or 90% by more than 3 points. The decision is written to
   ``configs/frozen/conformal.yaml`` and frozen before the test fold.
4. Rolling split-conformal scores for every fold, from earlier periods only (F1 <- F0,
   F2 <- F1, F3 <- F1-F2), so the calibrated coverage shown is honest out-of-sample.

Outputs: aggregate results (``artifacts/results/validation_quantiles.parquet``), the report
``reports/validation/quantiles.md`` and an aggregate PIT figure. Item-level frames stay in the
local cache (ADR 0006). Validation only; nothing here reads F4.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from opticast.backtest.metrics import (
    central_intervals,
    interval_metrics,
    naive_scales,
    quantile_grid_cdf,
    quantile_metrics,
    randomised_pit,
)
from opticast.backtest.runner import BacktestSettings, Tracker, run_backtest, score_period
from opticast.backtest.stage import _table, with_fold_mean
from opticast.calibration.conformal import apply_offsets, conformal_offsets, needs_conformal
from opticast.config import BacktestConfig, ConfigError, DataConfig, Fold, ForecastConfig
from opticast.data.loader import load_sales
from opticast.forecasting.quantiles import qcol, quantile_columns
from opticast.models.base import Forecaster
from opticast.models.croston_sba import CrostonSBA
from opticast.models.empirical import EmpiricalQuantile
from opticast.utils.cache import FrameCache
from opticast.utils.logging import get_logger
from opticast.utils.seeds import seed_everything

log = get_logger(__name__)

Frames = dict[tuple[str, str, int], pd.DataFrame]
DAILY_REPORT = [
    "coverage_50",
    "coverage_80",
    "coverage_90",
    "coverage_nondegenerate_90",
    "degenerate_share_90",
    "width_90",
    "scaled_pinball",
]
PERIOD_REPORT = [
    "hit_0.500",
    "hit_0.800",
    "hit_0.900",
    "hit_0.950",
    "hit_0.990",
    "zero_share_0.900",
    "scaled_pinball",
]


@dataclass
class ModelRun:
    """A model, the settings it must be run with (they key its cache) and its products."""

    model: Forecaster
    settings: BacktestSettings


@dataclass
class QuantileInputs:
    """The model runs to score (each with its own settings) and the cumulative fit log."""

    runs: list[ModelRun]
    cumulative_fits: list[Any] = field(default_factory=list)


def daily_metrics(
    frame: pd.DataFrame, scales: pd.DataFrame, levels: Sequence[float], rng: np.random.Generator
) -> dict[str, float]:
    """Interval coverage, degenerate share, scaled pinball and PIT bins for daily quantiles."""
    out = quantile_metrics(frame, scales, levels, quantile_columns(levels))
    for nominal, lower, upper in central_intervals(levels):
        out.update(interval_metrics(frame, qcol(lower), qcol(upper), nominal))
    cdf = quantile_grid_cdf(frame[quantile_columns(levels)].to_numpy(), levels)
    pit = randomised_pit(frame["y"].to_numpy(), cdf, rng)
    counts, _ = np.histogram(pit, bins=10, range=(0.0, 1.0))
    for i, share in enumerate(counts / max(len(pit), 1)):
        out[f"pit_bin_{i}"] = float(share)
    out["rows_scored"] = float(len(frame))
    return out


def period_metrics(
    frame: pd.DataFrame, scales: pd.DataFrame, levels: Sequence[float], p: int
) -> dict[str, float]:
    """Hit rates, scaled pinball and the share of zero order-up-to levels at tau = 0.9."""
    out = score_period(frame, scales, levels, p)
    if 0.9 in levels:
        out["zero_share_0.900"] = float((frame[qcol(0.9)] <= 0).mean())
    return out


def _coverage_for_decision(
    row: pd.Series, product: str, check: Sequence[float]
) -> dict[float, float]:
    if product == "daily":
        return {lv: float(row[f"coverage_{round(lv * 100)}"]) for lv in check}
    return {lv: float(row[f"hit_{lv:.3f}"]) for lv in check}


def evaluate(
    frames: dict[str, Frames],
    backtest_cfg: BacktestConfig,
    forecast_cfg: ForecastConfig,
    sales: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Raw and rolling-conformal metrics per fold; the conformal decision per product."""
    rng = np.random.default_rng(forecast_cfg.seed)
    targets = list(backtest_cfg.validation_folds)
    scales = {f.name: naive_scales(sales[sales["d_num"] <= f.train_end_d]) for f in targets}
    rows: list[dict[str, Any]] = []
    for model_name, by_key in frames.items():
        products = sorted({(product, p) for (_, product, p) in by_key})
        for product, p in products:
            levels = (
                forecast_cfg.daily_levels if product == "daily" else forecast_cfg.protection_levels
            )
            for fold in targets:
                frame = by_key.get((fold.name, product, p))
                if frame is None:
                    continue
                sources = backtest_cfg.calibration_sources.get(fold.name, ())
                calibration = [
                    by_key[(s, product, p)] for s in sources if (s, product, p) in by_key
                ]
                variants = {"raw": frame}
                if calibration and len(calibration) == len(sources):
                    offsets = conformal_offsets(
                        pd.concat(calibration, ignore_index=True), levels, scales[fold.name]
                    )
                    variants["conformal"] = apply_offsets(frame, levels, offsets, scales[fold.name])
                for variant, scored in variants.items():
                    metrics = (
                        daily_metrics(scored, scales[fold.name], levels, rng)
                        if product == "daily"
                        else period_metrics(scored, scales[fold.name], levels, p)
                    )
                    rows.append(
                        {
                            "model": model_name,
                            "product": product,
                            "P": p,
                            "fold": fold.name,
                            "variant": variant,
                            **metrics,
                        }
                    )
    results = pd.DataFrame(rows)
    decision = _decide(results, forecast_cfg)
    return results, decision


def _mean_coverage(
    results: pd.DataFrame, variant: str, check: Sequence[float]
) -> dict[tuple[str, str, int], dict[float, float]]:
    part = results[results["variant"] == variant]
    numeric = part.select_dtypes("number").columns.drop("P", errors="ignore")
    means = part.groupby(["model", "product", "P"])[list(numeric)].mean().reset_index()
    return {
        (str(row["model"]), str(row["product"]), int(row["P"])): _coverage_for_decision(
            row, str(row["product"]), check
        )
        for _, row in means.iterrows()
    }


def _coverage_error(observed: dict[float, float]) -> float:
    return float(np.mean([abs(v - lv) for lv, v in observed.items()]))


def _decide(results: pd.DataFrame, forecast_cfg: ForecastConfig) -> dict[str, Any]:
    """Two-part rule, decided on F1-F3 and frozen before the test fold.

    Conformal is switched on when (a) raw coverage misses a checked level by more than the
    trigger, and (b) the rolling conformal forecasts (scored out of sample on the same folds)
    have a smaller mean absolute coverage error than the raw ones. Part (b) stops the switch
    from firing where adjustment cannot help, e.g. daily count intervals whose excess
    coverage comes from the zero mass at an inclusive lower bound of 0.
    """
    check = forecast_cfg.conformal_check_levels
    raw = _mean_coverage(results, "raw", check)
    adjusted = _mean_coverage(results, "conformal", check)
    entries = []
    for key, observed in raw.items():
        model, product, p = key
        misses = needs_conformal(observed, check, forecast_cfg.conformal_trigger)
        after = adjusted.get(key)
        helps = after is not None and _coverage_error(after) < _coverage_error(observed)
        entries.append(
            {
                "model": model,
                "product": product,
                "P": p,
                "raw_coverage_f1_f3": {f"{k:.2f}": round(v, 4) for k, v in observed.items()},
                "conformal_coverage_f1_f3": (
                    {f"{k:.2f}": round(v, 4) for k, v in after.items()} if after else None
                ),
                "raw_misses_trigger": bool(misses),
                "conformal_reduces_error": bool(helps),
                "conformal": bool(misses and helps),
            }
        )
    return {
        "rule": (
            f"conformal on when raw F1-F3 mean coverage misses any of {list(check)} by more "
            f"than {forecast_cfg.conformal_trigger:.2f} and rolling conformal coverage on "
            "F1-F3 has a smaller mean absolute coverage error"
        ),
        "decisions": entries,
    }


def collect_frames(
    inputs: QuantileInputs,
    sales: pd.DataFrame,
    folds: Sequence[Fold],
    *,
    cache: FrameCache | None,
    tracker: Tracker | None,
) -> tuple[dict[str, Frames], pd.DataFrame]:
    """Run every model on ``folds`` and keep the scored item-level frames per model."""
    frames: dict[str, Frames] = {}
    raw_rows = []
    for run in inputs.runs:
        store: Frames = frames.setdefault(run.model.name, {})
        log.info("quantiles.model", extra={"model": run.model.name})
        raw_rows.append(
            run_backtest(
                run.model, sales, folds, run.settings, tracker=tracker, cache=cache, frames=store
            )
        )
    return frames, pd.concat(raw_rows, ignore_index=True)


def _pit_figure(results: pd.DataFrame, path: Path) -> Path | None:
    daily = results[(results["product"] == "daily")]
    if daily.empty:
        return None
    bins = [f"pit_bin_{i}" for i in range(10)]
    models = sorted(daily["model"].unique())
    fig, axes = plt.subplots(1, len(models), figsize=(4 * len(models), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    x = np.arange(10) / 10 + 0.05
    for ax, model in zip(axes, models, strict=True):
        for variant, colour, offset in (
            ("raw", "#9aa5b1", -0.022),
            ("conformal", "#2a6f97", 0.022),
        ):
            part = daily[(daily["model"] == model) & (daily["variant"] == variant)]
            if part.empty:
                continue
            ax.bar(
                x + offset, part[bins].mean().to_numpy(), width=0.044, color=colour, label=variant
            )
        ax.axhline(0.1, color="black", linewidth=0.8, linestyle="--")
        ax.set(title=model, xlabel="randomised PIT", xlim=(0, 1))
    axes[0].set_ylabel("share (F1-F3 mean)")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)
    return path


def _with_variant(frame: pd.DataFrame) -> pd.DataFrame:
    labelled = frame.copy()
    labelled["model"] = labelled["model"] + " (" + labelled["variant"] + ")"
    return labelled


def write_outputs(
    results: pd.DataFrame,
    decision: dict[str, Any],
    *,
    repo_root: Path,
    data_hash: str,
    backtest_cfg: BacktestConfig,
    fit_times: pd.DataFrame,
) -> Path:
    """Results parquet, frozen decision file, PIT figure and the Markdown report."""
    out_dir = repo_root / "artifacts" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_parquet(out_dir / "validation_quantiles.parquet", index=False)

    frozen = repo_root / "configs" / "frozen" / "conformal.yaml"
    frozen.parent.mkdir(parents=True, exist_ok=True)
    header = (
        "# Generated by `opticast quantiles` from validation folds F1-F3. Do not edit by hand.\n"
        "# Frozen before the test fold; changing it after prereg-v1 is a logged deviation.\n"
    )
    payload = {"data_hash": data_hash, **decision}
    frozen.write_text(header + yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    figure = _pit_figure(
        results, repo_root / "reports" / "validation" / "figures" / "pit_daily.png"
    )
    report = repo_root / "reports" / "validation" / "quantiles.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        _report_text(results, decision, data_hash, backtest_cfg, fit_times, figure is not None),
        encoding="utf-8",
    )
    return report


PIT_TEXT = """## Randomised PIT, daily quantiles

A calibrated forecast gives a flat histogram (dashed line at 0.1). The PIT is randomised
because the plain PIT of a count forecast is not uniform even when the forecast is
calibrated. With a 7-level grid it is a coarse diagnostic, not a test.

![PIT](figures/pit_daily.png)
"""

INTRO = """Raw quantiles are scored first. Conformal rows use rolling split-conformal offsets per
quantile level, in item-scale units, computed only from earlier periods ({sources}; F0 is a
refit at d_1801 that forecasts the last 28 days of F1's training window). Daily sales are not
exchangeable, so no finite-sample guarantee is claimed: the coverage below is what was
observed. Intervals use inclusive bounds; `degenerate_share_90` is the share of 90% intervals
with equal bounds (usually [0, 0]) and `coverage_nondegenerate_90` the coverage of the rest.
For P-day totals, `hit_tau` is the share of realised totals at or below the tau-quantile and
`zero_share_0.900` the share of zero 0.9-quantiles. With integer-valued quantiles (the
empirical baseline) many scores are exactly 0, so an offset is often 0: such a quantile can
only move in whole units, and conformal adjustment cannot narrow it."""


def _decision_table(decision: dict[str, Any]) -> str:
    entries = decision["decisions"]
    if not entries:
        return "(no models scored)"
    levels = list(entries[0]["raw_coverage_f1_f3"])
    header = (
        "| model | product | P | "
        + " | ".join(f"raw {lv}" for lv in levels)
        + " | "
        + " | ".join(f"conformal {lv}" for lv in levels)
        + " | misses by > trigger | conformal helps | conformal |"
    )
    rule = "| " + " | ".join("---" for _ in range(2 * len(levels) + 6)) + " |"

    def fmt(values: dict[str, float] | None, lv: str) -> str:
        return f"{values[lv]:.3f}" if values else ""

    lines = [
        f"| {d['model']} | {d['product']} | {d['P'] or ''} | "
        + " | ".join(fmt(d["raw_coverage_f1_f3"], lv) for lv in levels)
        + " | "
        + " | ".join(fmt(d["conformal_coverage_f1_f3"], lv) for lv in levels)
        + f" | {'yes' if d['raw_misses_trigger'] else 'no'}"
        + f" | {'yes' if d['conformal_reduces_error'] else 'no'}"
        + f" | {'on' if d['conformal'] else 'off'} |"
        for d in entries
    ]
    return "\n".join([header, rule, *lines])


def _timing_table(fit_times: pd.DataFrame) -> str:
    header = "| fit | count | mean trees | mean (s) | total (s) |\n| --- | --- | --- | --- | --- |"
    if fit_times.empty:
        return header + "\n| (all cached) | | | | |"
    lines = [
        f"| {label} | {n} | {trees:.0f} | {mean_s:.1f} | {total_s:.1f} |"
        for label, n, trees, mean_s, total_s in zip(
            fit_times["label"].astype(str).tolist(),
            fit_times["fits_n"].astype(int).tolist(),
            fit_times["trees_mean"].astype(float).tolist(),
            fit_times["mean_s"].astype(float).tolist(),
            fit_times["total_s"].astype(float).tolist(),
            strict=True,
        )
    ]
    return "\n".join([header, *lines])


def _report_text(
    results: pd.DataFrame,
    decision: dict[str, Any],
    data_hash: str,
    backtest_cfg: BacktestConfig,
    fit_times: pd.DataFrame,
    has_figure: bool,
) -> str:
    test_name = backtest_cfg.test_fold.name
    sources = ", ".join(
        f"{k} <- {'+'.join(v)}"
        for k, v in backtest_cfg.calibration_sources.items()
        if k != test_name
    )
    sections = []
    daily = results[results["product"] == "daily"]
    if not daily.empty:
        sections.append(
            "## Daily quantiles (origin = fold cutoff, horizon 28)\n\n"
            + _table(with_fold_mean(_with_variant(daily), DAILY_REPORT), DAILY_REPORT)
        )
    for p in sorted(results.loc[results["product"] == "period", "P"].unique()):
        part = results[(results["product"] == "period") & (results["P"] == p)]
        sections.append(
            f"## Protection-period totals, P = {int(p)} (weekly origins, complete targets)\n\n"
            + _table(with_fold_mean(_with_variant(part), PERIOD_REPORT), PERIOD_REPORT)
        )
    if has_figure:
        sections.append(PIT_TEXT)
    sections.append(
        "## LightGBM cumulative fit times on this machine\n\n" + _timing_table(fit_times)
    )
    stamp = datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC")
    head = [
        "# Quantile calibration: validation folds F1-F3",
        f"Generated {stamp} by `opticast quantiles`. Validation only; the test fold was not "
        f"read. Data hash `{data_hash}`. These are diagnostics for model development, not "
        "evidence for any hypothesis.",
        INTRO.format(sources=sources),
        "## Conformal decision (frozen in `configs/frozen/conformal.yaml`)",
        f"Rule: {decision['rule']}.",
        _decision_table(decision),
    ]
    return "\n\n".join([*head, *sections]) + "\n"


def fit_time_table(fits: Sequence[Any]) -> pd.DataFrame:
    if not fits:
        return pd.DataFrame()
    frame = pd.DataFrame(
        [{"label": f.label, "trees": f.trees, "wall_s": f.profile.wall_s} for f in fits]
    )
    return (
        frame.groupby("label")
        .agg(
            fits_n=("wall_s", "count"),
            trees_mean=("trees", "mean"),
            mean_s=("wall_s", "mean"),
            total_s=("wall_s", "sum"),
        )
        .reset_index()
    )


def default_inputs(
    sales: pd.DataFrame,
    forecast_cfg: ForecastConfig,
    periods: Sequence[int],
    data_hash: str,
    repo_root: Path,
    horizon: int,
) -> QuantileInputs:
    """Baselines plus the LightGBM daily model chosen on Day 4 and the cumulative model."""
    from opticast.models.lgbm import LightGBMDaily, QuantileBank  # noqa: PLC0415
    from opticast.models.lgbm_cumulative import LightGBMCumulative  # noqa: PLC0415
    from opticast.models.lgbm_stage import covariates_of, settings_from_repo  # noqa: PLC0415

    selection_file = repo_root / "artifacts" / "results" / "lgbm_selection.json"
    if not selection_file.is_file():
        raise ConfigError("No Tweedie power selected yet: run `make lgbm` first.")
    power = float(json.loads(selection_file.read_text())["tweedie_power"])
    lgbm_settings = settings_from_repo(repo_root, forecast_cfg.seed)
    covariates = covariates_of(sales)
    window = forecast_cfg.history_window
    base = BacktestSettings(
        horizon=horizon,
        daily_levels=forecast_cfg.daily_levels,
        protection_levels=forecast_cfg.protection_levels,
        protection_periods=list(periods),
        seed=forecast_cfg.seed,
        data_hash=data_hash,
        extra={"history_window": window, "sba_alpha": forecast_cfg.sba_alpha},
    )
    # Same settings as `opticast lgbm`, so its cached F1-F3 forecasts are reused.
    lgbm_daily = replace(base, protection_periods=[], extra={}, seed=lgbm_settings.seed)
    cumulative = LightGBMCumulative(covariates, lgbm_settings)
    baselines: list[Forecaster] = [
        CrostonSBA(alpha=forecast_cfg.sba_alpha, window=window),
        EmpiricalQuantile(window=window),
    ]
    return QuantileInputs(
        runs=[
            *(ModelRun(m, base) for m in baselines),
            ModelRun(LightGBMDaily(covariates, lgbm_settings, power, QuantileBank()), lgbm_daily),
            ModelRun(cumulative, replace(base, extra={})),
        ],
        cumulative_fits=cumulative.fits,
    )


def run_quantiles(
    data_cfg: DataConfig,
    backtest_cfg: BacktestConfig,
    forecast_cfg: ForecastConfig,
    *,
    repo_root: Path,
    periods: Sequence[int],
    tracker: Tracker | None = None,
    inputs: QuantileInputs | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Forecast F0-F3, score raw and conformal quantiles, freeze the decision, write report."""
    seed_everything(forecast_cfg.seed)
    if backtest_cfg.calibration_fold is None:
        raise ConfigError("configs/backtest.yaml has no calibration fold (F0).")
    validation = list(backtest_cfg.validation_folds)
    sales = load_sales(
        max(f.window_end_d for f in validation), data_config=data_cfg, backtest_config=backtest_cfg
    )
    manifest = data_cfg.paths.manifest_file
    data_hash = (
        json.loads(manifest.read_text())["processed_content_sha256"]
        if manifest.is_file()
        else "unknown"
    )
    if inputs is None:
        inputs = default_inputs(
            sales, forecast_cfg, periods, data_hash, repo_root, backtest_cfg.horizon
        )
    folds = [backtest_cfg.calibration_fold, *validation]
    cache = FrameCache(repo_root / "artifacts" / "cache")
    frames, _ = collect_frames(inputs, sales, folds, cache=cache, tracker=tracker)
    results, decision = evaluate(frames, backtest_cfg, forecast_cfg, sales)
    decision["periods"] = [int(p) for p in periods]
    write_outputs(
        results,
        decision,
        repo_root=repo_root,
        data_hash=data_hash,
        backtest_cfg=backtest_cfg,
        fit_times=fit_time_table(inputs.cumulative_fits),
    )
    log.info("quantiles.done", extra={"rows": len(results)})
    return results, decision
