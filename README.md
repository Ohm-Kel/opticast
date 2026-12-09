# OptiCast — Probabilistic Demand Forecasting and Inventory Optimisation

[![CI](https://github.com/Ohm-Kel/opticast/actions/workflows/ci.yml/badge.svg)](https://github.com/Ohm-Kel/opticast/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.12-blue)
![Licence](https://img.shields.io/badge/licence-MIT-green)

> Status: **Day 5 of 14**: data pipeline, EDA, backtest harness, baselines, LightGBM daily models and P-day quantiles with conformal calibration. The full README (results, demo, architecture)
> arrives with the core release on 20 December 2026. The specification is in
> [`docs/SPEC.md`](docs/SPEC.md).

## Problem

Retailers order stock from forecasts. A point forecast says how much demand to expect, but
not how much stock protects against a bad week. OptiCast asks: *can probabilistic demand
forecasting reduce inventory costs compared with traditional replenishment strategies, and
under which demand patterns and cost conditions?* It replicates and extends published work
on the M5 Walmart data (see `docs/SPEC.md`, Research positioning); it does not claim novelty.

## Getting started

```bash
# 1. Environment (macOS: brew install uv libomp)
uv sync && uv run pre-commit install

# 2a. No Kaggle account? Build a synthetic dataset with the same raw layout
make data-synthetic

# 2b. Real data: accept the M5 rules on Kaggle, save ~/.kaggle/kaggle.json, then
make download data

# 3. Exploratory analysis (reads up to d_1829 only) -> reports/eda/eda.md
make eda

# 4. Baselines on validation folds F1-F3 -> reports/validation/baselines.md, MLflow
make baselines
make mlflow        # optional: browse runs at http://127.0.0.1:5000

# 5. LightGBM: benchmark first, then the daily models on F1-F3
make lgbm-benchmark
make lgbm

# 6. Checks
make check
```

`make data` writes `data/processed/sales.parquet` (one row per item-day from each item's
first sale) and `data/processed/manifest.json` (input hashes, content hash, counts, every
validation check).

## Project structure

```text
src/opticast/      package (data/ for SQL, ingest, validation, synthetic data, guarded loader)
configs/           data scope and fixed backtest folds
tests/             unit and integration tests (synthetic data)
scripts/           download and, later, evaluation and deployment scripts
docs/              SPEC.md, ADRs, data card (Day 2)
```

## Data

M5 Forecasting competition data (University of Nicosia, hosted on Kaggle), used for
non-commercial education under the competition rules. Raw, processed and item-level real data
are never committed or published; the public demo uses synthetic data with the same schema.
See [ADR 0006](docs/adr/0006-data-licence.md) and the [data card](docs/data_card.md).

## Licence

MIT. See [LICENSE](LICENSE).
