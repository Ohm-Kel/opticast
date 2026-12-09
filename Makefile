.PHONY: setup download data data-synthetic eda test test-fast lint format typecheck check clean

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
