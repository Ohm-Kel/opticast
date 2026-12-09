.PHONY: setup download data data-synthetic eda baselines mlflow lgbm-benchmark lgbm quantiles quantiles-p10 test test-fast lint format typecheck check clean

setup:            ## install the locked environment and git hooks
	uv sync
	uv run pre-commit install

download:         ## fetch M5 from Kaggle into data/raw (token + accepted rules needed)
	bash scripts/download_m5.sh

data:             ## build data/processed/sales.parquet + manifest.json from data/raw
	uv run opticast data

data-synthetic:   ## generate synthetic raw files and build them (no Kaggle needed)
	uv run opticast data-synthetic

eda:              ## EDA on days up to d_1829: figures + reports/eda/eda.md
	uv run opticast eda

baselines:        ## score Seasonal Naive, Croston-SBA, empirical on F1-F3 (logs to MLflow)
	uv run opticast baselines

lgbm-benchmark:   ## time one Tweedie and one quantile LightGBM fit on F1 (run before lgbm)
	uv run opticast lgbm-benchmark

lgbm:             ## LightGBM daily models (all Tweedie powers) on F1-F3
	uv run opticast lgbm

quantiles-p10:    ## P = 10 quantile models only, raw coverage and conformal decision (run first)
	uv run opticast quantiles --periods 10

quantiles:        ## P-day quantile models for every configured P, calibration report (after lgbm)
	uv run opticast quantiles

mlflow:           ## MLflow UI on the local SQLite store (http://127.0.0.1:5000)
	uv run mlflow ui --backend-store-uri sqlite:///mlflow/mlflow.db --port 5000

test:             ## full test suite with coverage
	uv run pytest --cov --cov-report=term-missing

test-fast:        ## tests that do not need DuckDB
	uv run pytest -m "not sql"

lint:
	uv run ruff check src tests
	uv run black --check src tests

format:
	uv run ruff check --fix src tests
	uv run black src tests

typecheck:
	uv run mypy

check: lint typecheck test

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache .coverage data/synthetic
