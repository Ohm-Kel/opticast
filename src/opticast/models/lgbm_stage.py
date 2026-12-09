"""``opticast lgbm-benchmark`` and ``opticast lgbm``.

The benchmark times one Tweedie fit and one quantile fit on F1 before the full grid is run,
and extrapolates the cost of the daily grid and of the Day 5 P-day grid from the measured
times. Measured, not assumed: whether P = 8 and 14 fit in the schedule is decided from it.

``opticast lgbm`` scores every Tweedie power on F1-F3 with shared quantile models, picks the
power with the lowest mean WRMSSE (ties go to the lower power) and writes a validation report
with feature importance. Validation only; nothing here reads F4.
"""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from opticast.backtest.runner import BacktestSettings, Tracker, run_backtest
from opticast.backtest.stage import DAILY_COLUMNS, _table, with_fold_mean
from opticast.config import (
    BacktestConfig,
    DataConfig,
    ForecastConfig,
    InventoryConfig,
)
from opticast.data.loader import load_sales
from opticast.models.lgbm import LgbmSettings, LightGBMDaily, QuantileBank
from opticast.utils.cache import FrameCache
from opticast.utils.logging import get_logger
from opticast.utils.profiling import machine_info, profile
from opticast.utils.seeds import seed_everything

log = get_logger(__name__)


def _load(data_cfg: DataConfig, backtest_cfg: BacktestConfig) -> tuple[pd.DataFrame, str]:
    validation = [f for f in backtest_cfg.folds if f.role == "validation"]
    sales = load_sales(
        max(f.window_end_d for f in validation), data_config=data_cfg, backtest_config=backtest_cfg
    )
    manifest = data_cfg.paths.manifest_file
    data_hash = (
        json.loads(manifest.read_text())["processed_content_sha256"]
        if manifest.is_file()
        else "unknown"
    )
    return sales, data_hash


def covariates_of(sales: pd.DataFrame) -> pd.DataFrame:
    """Calendar and price columns only: everything known in advance, no sales."""
    return sales.drop(columns=["sales"])


def run_benchmark(
    data_cfg: DataConfig,
    backtest_cfg: BacktestConfig,
    settings: LgbmSettings,
    forecast_cfg: ForecastConfig,
    inventory_cfg: InventoryConfig,
    *,
    repo_root: Path,
    tracker: Tracker | None = None,
) -> dict[str, Any]:
    """Time feature building, one Tweedie fit and one quantile fit at the F1 cutoff."""
    seed_everything(settings.seed)
    sales, data_hash = _load(data_cfg, backtest_cfg)
    f1 = backtest_cfg.folds[0]
    model = LightGBMDaily(covariates_of(sales), settings, settings.tweedie_powers[1])
    history = sales[sales["d_num"] <= f1.train_end_d]
    with profile("features") as feat_prof:
        train, future = model._frames(history, f1.train_end_d, backtest_cfg.horizon)
    point_params = settings.lgb_params(
        objective="tweedie", tweedie_variance_power=model.power, metric="tweedie"
    )
    model._fit_predict("point", train, future, point_params, f1.train_end_d)
    model._fit_predict(
        "q0.9",
        train,
        future,
        settings.lgb_params(objective="quantile", alpha=0.9, metric="quantile"),
        f1.train_end_d,
    )
    point_fit, quantile_fit = model.fits
    n_val = sum(f.role == "validation" for f in backtest_cfg.folds)
    n_daily = len(forecast_cfg.daily_levels)
    n_period = len(forecast_cfg.protection_levels)
    daily_fits = len(settings.tweedie_powers) * n_val + n_daily * n_val
    per_p_fits = n_period * len(backtest_cfg.folds)  # Day 5: one model per level and cutoff
    avg = (point_fit.profile.wall_s + quantile_fit.profile.wall_s) / 2
    result: dict[str, Any] = {
        "generated_at": datetime.now(tz=UTC).strftime("%Y-%m-%d %H:%M UTC"),
        "data_hash": data_hash,
        "machine": machine_info(),
        "num_threads": settings.num_threads,
        "train_rows": point_fit.train_rows,
        "feature_wall_s": feat_prof.wall_s,
        "point_wall_s": point_fit.profile.wall_s,
        "point_trees": point_fit.trees,
        "quantile_wall_s": quantile_fit.profile.wall_s,
        "quantile_trees": quantile_fit.trees,
        "rss_high_water_mb": quantile_fit.profile.rss_high_water_mb,
        "daily_grid_fits": daily_fits,
        "daily_grid_estimate_min": daily_fits * avg / 60 + n_val * feat_prof.wall_s / 60,
        "period_fits_per_p": per_p_fits,
        "period_estimate_min_per_p": per_p_fits * avg / 60,
    }
    out = repo_root / "reports" / "validation"
    out.mkdir(parents=True, exist_ok=True)
    (repo_root / "artifacts" / "results").mkdir(parents=True, exist_ok=True)
    (repo_root / "artifacts" / "results" / "lgbm_benchmark.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    r = result
    (out / "lgbm_benchmark.md").write_text(
        f"""# LightGBM benchmark (F1 cutoff)

Generated {r['generated_at']}. Machine: {r['machine']['platform']} ({r['machine']['machine']}),
Python {r['machine']['python']}, {r['num_threads']} threads. Data hash `{r['data_hash']}`.

| Step | Wall time (s) | Trees |
| --- | --- | --- |
| Build features (train + forecast rows) | {r['feature_wall_s']:.1f} | |
| Tweedie point fit and predict | {r['point_wall_s']:.1f} | {r['point_trees']} |
| Quantile fit, level 0.9 | {r['quantile_wall_s']:.1f} | {r['quantile_trees']} |

Training rows: {r['train_rows']:,}. Process peak memory: {r['rss_high_water_mb']:,.0f} MB.

| Extrapolation (from the measured mean fit time) | Fits | Minutes |
| --- | --- | --- |
| Daily grid, F1-F3 | {r['daily_grid_fits']} | {r['daily_grid_estimate_min']:.1f} |
| P-day grid, per P | {r['period_fits_per_p']} | {r['period_estimate_min_per_p']:.1f} |

The daily grid covers every Tweedie power plus {n_daily} quantile levels; the P-day grid
covers {n_period} levels at {len(backtest_cfg.folds)} cutoffs. Extrapolations assume every
fit costs the mean of the two measured fits; early stopping makes real fits vary.
""",
        encoding="utf-8",
    )
    if tracker is not None:
        tracker.log_run(
            "lgbm-benchmark-F1",
            {"num_threads": settings.num_threads},
            {k: float(v) for k, v in result.items() if isinstance(v, int | float)},
            {"stage": "validation", "data_hash": data_hash},
        )
    return result


def _importance_figure(models: list[LightGBMDaily], path: Path) -> Path:
    gains = pd.concat(
        [pd.concat(m.importance.values(), axis=1).mean(axis=1) for m in models], axis=1
    ).mean(axis=1)
    share = (gains / gains.sum()).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(share.index, share.to_numpy(), color="#2a6f97")
    ax.set(title="LightGBM point model: share of total gain (F1-F3 mean)", xlabel="Share")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120, metadata={"Software": None})
    plt.close(fig)
    return path


def run_lgbm_daily(
    data_cfg: DataConfig,
    backtest_cfg: BacktestConfig,
    settings: LgbmSettings,
    forecast_cfg: ForecastConfig,
    *,
    repo_root: Path,
    tracker: Tracker | None = None,
) -> pd.DataFrame:
    """Score every Tweedie power on F1-F3; write results, selection and report."""
    seed_everything(settings.seed)
    sales, data_hash = _load(data_cfg, backtest_cfg)
    covariates = covariates_of(sales)
    validation = [f for f in backtest_cfg.folds if f.role == "validation"]
    bt = BacktestSettings(
        horizon=backtest_cfg.horizon,
        daily_levels=forecast_cfg.daily_levels,
        protection_levels=forecast_cfg.protection_levels,
        protection_periods=[],
        seed=settings.seed,
        data_hash=data_hash,
    )
    cache = FrameCache(repo_root / "artifacts" / "cache")
    bank = QuantileBank()
    models = [LightGBMDaily(covariates, settings, power, bank) for power in settings.tweedie_powers]
    results = pd.concat(
        [run_backtest(m, sales, validation, bt, tracker=tracker, cache=cache) for m in models],
        ignore_index=True,
    )
    means = results.groupby("model")["wrmsse"].mean()
    by_power = {m.name: m.power for m in models}
    best = min(means.index, key=lambda name: (round(means[name], 6), by_power[name]))
    selection = {
        "tweedie_power": by_power[best],
        "model": best,
        "mean_wrmsse": {k: float(v) for k, v in means.items()},
        "rule": "lowest mean WRMSSE on F1-F3; ties to the lower power",
        "data_hash": data_hash,
    }
    out_dir = repo_root / "artifacts" / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    results.to_parquet(out_dir / "validation_lgbm_daily.parquet", index=False)
    (out_dir / "lgbm_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")
    fitted = [m for m in models if m.importance]
    figure = None
    if fitted:
        figure = _importance_figure(
            fitted, repo_root / "reports" / "validation" / "figures" / "lgbm_importance.png"
        )
    fits = pd.DataFrame(
        [
            {
                "model": m.name,
                "label": f.label,
                "origin": f.origin_d,
                "trees": f.trees,
                "wall_s": f.profile.wall_s,
            }
            for m in models
            for f in m.fits
        ]
    )
    timing = (
        fits.groupby("label")["wall_s"]
        .agg(fits_n="count", mean_s="mean", total_s="sum")
        .reset_index()
        if not fits.empty
        else pd.DataFrame()
    )
    table = with_fold_mean(results, DAILY_COLUMNS)
    timing_md = (
        "\n".join(
            f"| {label} | {n} | {mean_s:.1f} | {total_s:.1f} |"
            for label, n, mean_s, total_s in zip(
                timing["label"].astype(str).tolist(),
                timing["fits_n"].astype(int).tolist(),
                timing["mean_s"].astype(float).tolist(),
                timing["total_s"].astype(float).tolist(),
                strict=True,
            )
        )
        if not timing.empty
        else "| (all cached) | | | |"
    )
    report = repo_root / "reports" / "validation" / "lgbm_daily.md"
    report.write_text(
        f"""# LightGBM daily models: validation folds F1-F3

Generated {datetime.now(tz=UTC).strftime('%Y-%m-%d %H:%M UTC')} by `opticast lgbm`. Validation
only; the test fold F4 was not read. Data hash `{data_hash}`. Quantile models are shared by
all Tweedie variants, so their columns are identical across rows of the same fold.
`forecast_wall_s` counts the shared quantile fits once, under the first variant run; the
other variants show only their point fit. Compare costs with the fit-time table below.

{_table(table, DAILY_COLUMNS)}

**Tweedie power selected: {selection['tweedie_power']}** ({selection['rule']}). This is a
development choice on validation data, not a test result.

## Fit times on this machine

| Fit | Count | Mean (s) | Total (s) |
| --- | --- | --- | --- |
{timing_md}

{'![Feature importance](figures/lgbm_importance.png)' if figure else ''}
""",
        encoding="utf-8",
    )
    return results


def settings_from_repo(repo_root: Path, seed: int) -> LgbmSettings:
    return replace(
        LgbmSettings.from_yaml(repo_root / "configs" / "models" / "lgbm.yaml"), seed=seed
    )
