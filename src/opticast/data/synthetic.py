"""Synthetic data with the exact raw M5 file layout.

Why raw files and not a ready-made table: CI and the quick-start demo then run the same
DuckDB SQL as the real pipeline, so the SQL itself is tested without the Kaggle data
(whose redistribution terms are still to be confirmed, see docs/adr/0006).

Demand model per item (seeded, so output is reproducible):
    lambda_t = base_rate * weekday_effect[wday] * (1 + 0.5 * snap_t) * event_effect_t
    D_t ~ NegativeBinomial with mean lambda_t (gamma-Poisson mixture), thinned by an
    item-level intermittency probability, and zero before the item's launch day.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from opticast.config import DataConfig, DataPaths

FIRST_DATE = date(2011, 1, 29)  # a Saturday; M5 weeks start on Saturday
_WEEKDAYS = ("Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
_EVENTS = {
    (12, 25): ("Christmas", "National"),
    (7, 4): ("IndependenceDay", "National"),
    (10, 31): ("Halloween", "Cultural"),
    (2, 14): ("ValentinesDay", "Cultural"),
}


@dataclass(frozen=True)
class SyntheticSpec:
    """Size and randomness of a synthetic dataset."""

    n_days: int = 200
    items_per_dept: int = 3
    seed: int = 42
    store_id: str = "CA_1"
    cat_id: str = "FOODS"

    @property
    def scope_items(self) -> int:
        return 3 * self.items_per_dept  # FOODS_1, FOODS_2, FOODS_3


def make_calendar(n_days: int) -> pd.DataFrame:
    """Calendar with M5 columns for ``n_days`` observed days plus 28 future days."""
    total = n_days + 28
    days = [FIRST_DATE + timedelta(days=i) for i in range(total)]
    events = [_EVENTS.get((d.month, d.day), ("", "")) for d in days]
    snap_ca = [int(d.day <= 10) for d in days]
    return pd.DataFrame(
        {
            "date": [d.isoformat() for d in days],
            "wm_yr_wk": [11101 + i // 7 for i in range(total)],  # synthetic, consecutive week codes
            "weekday": [_WEEKDAYS[i % 7] for i in range(total)],
            "wday": [i % 7 + 1 for i in range(total)],
            "month": [d.month for d in days],
            "year": [d.year for d in days],
            "d": [f"d_{i + 1}" for i in range(total)],
            "event_name_1": [e[0] or None for e in events],
            "event_type_1": [e[1] or None for e in events],
            "event_name_2": [None] * total,
            "event_type_2": [None] * total,
            "snap_CA": snap_ca,
            "snap_TX": snap_ca,
            "snap_WI": snap_ca,
        }
    )


def _item_rows(spec: SyntheticSpec) -> list[tuple[str, str, str, str]]:
    """(item_id, dept_id, cat_id, store_id): the scope plus out-of-scope rows to test filters."""
    rows = []
    for dept in (1, 2, 3):
        for k in range(1, spec.items_per_dept + 1):
            item = f"{spec.cat_id}_{dept}_{k:03d}"
            rows.append((item, f"{spec.cat_id}_{dept}", spec.cat_id, spec.store_id))
            rows.append((item, f"{spec.cat_id}_{dept}", spec.cat_id, "CA_2"))  # other store
    for k in range(1, 3):  # other category, same store
        rows.append((f"HOBBIES_1_{k:03d}", "HOBBIES_1", "HOBBIES", spec.store_id))
    return rows


def make_sales_and_prices(
    spec: SyntheticSpec, calendar: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wide sales table (one column per day) and weekly price table."""
    rng = np.random.default_rng(spec.seed)
    n = spec.n_days
    wday = calendar["wday"].to_numpy()[:n]
    snap = calendar["snap_CA"].to_numpy()[:n]
    event = calendar["event_name_1"].notna().to_numpy()[:n]
    weeks = calendar["wm_yr_wk"].to_numpy()[:n]

    sales_records = []
    price_records = []
    for index, (item, dept, cat, store) in enumerate(_item_rows(spec)):
        launch = int(rng.integers(0, max(1, n // 3)))
        if index == 0:
            launch = 0  # guarantee at least one item spans the full history
        base = float(rng.lognormal(mean=0.0, sigma=1.0))
        weekday_effect = rng.uniform(0.8, 1.4, size=7)
        intermittency = float(rng.uniform(0.0, 0.6))
        dispersion = float(rng.uniform(0.5, 3.0))
        lam = base * weekday_effect[wday - 1] * (1 + 0.5 * snap) * np.where(event, 1.3, 1.0)
        gamma = rng.gamma(shape=dispersion, scale=lam / dispersion)
        demand = rng.poisson(gamma) * (rng.random(n) >= intermittency)
        demand[:launch] = 0
        demand[launch] = max(int(demand[launch]), 1)  # first sale on launch day
        sales_records.append(
            [
                f"{item}_{store}_evaluation",
                item,
                dept,
                cat,
                store,
                store.split("_")[0],
                *demand.astype(int).tolist(),
            ]
        )

        base_price = round(float(rng.uniform(1.0, 10.0)), 2)
        for week in np.unique(weeks[launch:]):
            change = 1.0 if rng.random() > 0.1 else float(rng.uniform(0.8, 1.1))
            price_records.append((store, item, int(week), round(base_price * change, 2)))

    columns = [
        "id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
        *[f"d_{i + 1}" for i in range(n)],
    ]
    sales = pd.DataFrame(sales_records, columns=columns)
    prices = pd.DataFrame(price_records, columns=["store_id", "item_id", "wm_yr_wk", "sell_price"])
    return sales, prices


def write_raw_files(spec: SyntheticSpec, raw_dir: Path) -> dict[str, Path]:
    """Write ``sales_train_evaluation.csv``, ``calendar.csv`` and ``sell_prices.csv``."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    calendar = make_calendar(spec.n_days)
    sales, prices = make_sales_and_prices(spec, calendar)
    paths = {
        "sales": raw_dir / "sales_train_evaluation.csv",
        "calendar": raw_dir / "calendar.csv",
        "prices": raw_dir / "sell_prices.csv",
    }
    sales.to_csv(paths["sales"], index=False)
    calendar.to_csv(paths["calendar"], index=False)
    prices.to_csv(paths["prices"], index=False)
    return paths


def synthetic_config(base: DataConfig, spec: SyntheticSpec, data_dir: Path) -> DataConfig:
    """Point a data config at a synthetic dataset in ``data_dir`` with matching bounds."""
    raw_dir = data_dir / "raw"
    processed_dir = data_dir / "processed"
    paths = DataPaths(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        audit_dir=data_dir / "audit",
        sales_csv=raw_dir / "sales_train_evaluation.csv",
        calendar_csv=raw_dir / "calendar.csv",
        prices_csv=raw_dir / "sell_prices.csv",
        processed_file=processed_dir / "sales.parquet",
        manifest_file=processed_dir / "manifest.json",
    )
    return replace(
        base,
        store_id=spec.store_id,
        cat_id=spec.cat_id,
        expected_raw_items=spec.scope_items,
        first_date=FIRST_DATE,
        last_date=FIRST_DATE + timedelta(days=spec.n_days - 1),
        last_d=spec.n_days,
        paths=paths,
    )
