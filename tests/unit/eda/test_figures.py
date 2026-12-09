"""Figure and descriptive-statistics code on synthetic data (no DuckDB needed)."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from helpers import reference_transform
from opticast.config import DataConfig
from opticast.eda import figures
from opticast.eda.demand_class import classify_items
from opticast.eda.run import calendar_effects, price_response, store_daily


def _sales(cfg: DataConfig) -> pd.DataFrame:
    sales = reference_transform(cfg.paths.raw_dir, cfg.store_id, cfg.cat_id)
    sales["date"] = pd.to_datetime(sales["date"])
    return sales


def test_store_daily_sums_items(synthetic_dataset: DataConfig) -> None:
    sales = _sales(synthetic_dataset)
    daily = store_daily(sales)
    assert daily["units"].sum() == sales["sales"].sum()
    assert daily["date"].is_monotonic_increasing


def test_calendar_effects_have_both_sides(synthetic_dataset: DataConfig) -> None:
    effects = calendar_effects(_sales(synthetic_dataset))
    assert "SNAP day" in effects
    without, with_ = effects["SNAP day"]
    assert without > 0 and with_ > 0


def test_price_response_is_relative(synthetic_dataset: DataConfig) -> None:
    binned = price_response(_sales(synthetic_dataset))
    assert {"price_mid", "units_rel", "n"} <= set(binned.columns)
    assert (binned["units_rel"] >= 0).all()


def _draw_all(cfg: DataConfig, out: Path) -> list[Path]:
    sales = _sales(cfg)
    classes = classify_items(sales, cutoff_d=int(sales["d_num"].max()))
    daily = store_daily(sales)
    return [
        figures.plot_store_total(daily, out / "store_total.png"),
        figures.plot_weekday_profile(sales, out / "weekday.png"),
        figures.plot_snap_events(calendar_effects(sales), out / "snap.png"),
        figures.plot_price_response(price_response(sales), out / "price.png"),
        figures.plot_zero_share(classes, out / "zero.png"),
        figures.plot_demand_classes(classes, out / "classes.png", adi_cutoff=1.32, cv2_cutoff=0.49),
    ]


def test_figures_written_and_deterministic(synthetic_dataset: DataConfig, tmp_path: Path) -> None:
    first = _draw_all(synthetic_dataset, tmp_path / "a")
    second = _draw_all(synthetic_dataset, tmp_path / "b")
    for a, b in zip(first, second, strict=True):
        assert a.stat().st_size > 1000
        assert (
            hashlib.sha256(a.read_bytes()).hexdigest() == hashlib.sha256(b.read_bytes()).hexdigest()
        )
