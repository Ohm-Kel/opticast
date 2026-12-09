# Changelog

All notable changes are documented here. Format: [Keep a Changelog](https://keepachangelog.com/);
versions follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- DuckDB SQL pipeline from raw M5 files to a validated long Parquet table with a manifest
  of input hashes, content hash, counts and checks.
- Synthetic data generator with the raw M5 file layout, used by CI and the quick start.
- `load_sales` with test-fold guard and an access audit log.
- Typed configuration for data scope and the fixed backtest folds.
- CI (lint, types, tests, synthetic end-to-end build) and pre-commit hooks.
