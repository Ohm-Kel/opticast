# Changelog

All notable changes are documented here. Format: [Keep a Changelog](https://keepachangelog.com/);
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Daily features with every sales input at least 28 days old (lags, rolling means, standard
  deviation, sale share), item age, prices and calendar, with feature- and target-leakage tests.
- Global LightGBM daily models: Tweedie point model (power chosen on F1-F3) and pinball-loss
  quantile models shared across Tweedie variants; early stopping inside the training window,
  then a refit up to the cutoff.
- `opticast lgbm-benchmark` (time and memory of one fit, extrapolated grid cost) and
  `opticast lgbm` (validation report with feature importance); ADR 0002.
- Model settings now enter forecast cache keys, so changing a model config never reuses
  stale forecasts.
- Backtest harness: weekly review origins with P-day targets kept inside each fold window,
  M5-style RMSSE/WRMSSE, scaled pinball, inclusive interval coverage with degenerate-interval
  share, randomised PIT for count forecasts, per-call profiling and a content-addressed cache.
- Baselines with daily and P-day quantiles: Seasonal Naive (residual quantiles), Croston-SBA
  (fixed alpha 0.1, own implementation cross-checked against statsforecast) and an empirical
  quantile baseline; `opticast baselines` scores F1-F3, logs to MLflow (SQLite) and writes
  `reports/validation/baselines.md`.
- EDA stage (`opticast eda`) reading only up to d_1829: Syntetos-Boylan demand classes,
  anomalous zero-sales run comparison (global, local Poisson, local sale-occurrence rules;
  retrospective and prospective flags; ADR 0008), MSTL decomposition with statsforecast,
  calendar and price descriptives, deterministic matplotlib figures, generated report.
- `load_eda_sales` with an enforced EDA boundary.
- Data card and ADR 0006 (data licence: non-commercial use, no redistribution).
- DuckDB SQL pipeline from raw M5 files to a validated long Parquet table with a manifest
  of input hashes, content hash, counts and checks.
- Synthetic data generator with the raw M5 file layout, used by CI and the quick start.
- `load_sales` with test-fold guard and an access audit log.
- Typed configuration for data scope and the fixed backtest folds.
- CI (lint, types, tests, synthetic end-to-end build) and pre-commit hooks.
