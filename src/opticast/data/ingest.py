"""Run the DuckDB SQL pipeline: raw Kaggle CSVs -> validated long Parquet + manifest.

Design notes
- SQL files are plain text in ``data/sql`` so the transformation is reviewable as SQL.
- Values are injected through ``render_sql`` with quoted literals, never string concatenation
  of user input; the only inputs are paths and scope values from ``configs/data.yaml``.
- Validation runs on the result before anything is written, so a bad build never
  overwrites a good Parquet file.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd

from opticast import __version__
from opticast.config import DataConfig, find_repo_root
from opticast.data.validate import ValidationReport, validate_sales
from opticast.utils.hashing import sha256_file, sha256_files
from opticast.utils.logging import get_logger

log = get_logger(__name__)

SQL_FILES: tuple[str, ...] = ("01_stg_sales.sql", "02_sales_long.sql")
_PLACEHOLDER = re.compile(r"\{\{\s*([a-z_]+)\s*\}\}")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class IngestError(RuntimeError):
    """Raised when inputs are missing or the SQL pipeline cannot run."""


def sql_literal(value: str | Path) -> str:
    """Quote a value as a SQL string literal, doubling embedded single quotes."""
    return "'" + str(value).replace("'", "''") + "'"


def sql_identifier(name: str) -> str:
    """Quote a column name after checking it is a plain identifier."""
    if not _IDENTIFIER.match(name):
        raise IngestError(f"Unsafe SQL identifier: {name!r}")
    return f'"{name}"'


def render_sql(template: str, params: dict[str, str]) -> str:
    """Replace ``{{name}}`` placeholders; every placeholder must have a value."""

    def substitute(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in params:
            raise IngestError(f"No value for SQL placeholder {{{{{key}}}}}")
        return params[key]

    return _PLACEHOLDER.sub(substitute, template)


def split_statements(script: str) -> list[str]:
    """Split a SQL script on semicolons that end a line, dropping comment-only chunks."""
    statements = []
    for chunk in re.split(r";\s*(?:\n|$)", script):
        body = "\n".join(
            line for line in chunk.splitlines() if not line.strip().startswith("--")
        ).strip()
        if body:
            statements.append(body)
    return statements


def load_sql(name: str) -> str:
    """Read a packaged SQL file."""
    return resources.files("opticast.data").joinpath("sql", name).read_text(encoding="utf-8")


def sql_params(config: DataConfig) -> dict[str, str]:
    """Build the placeholder values for the SQL templates from the data config."""
    state = config.store_id.split("_", maxsplit=1)[0]
    return {
        "sales_csv": sql_literal(config.paths.sales_csv),
        "calendar_csv": sql_literal(config.paths.calendar_csv),
        "prices_csv": sql_literal(config.paths.prices_csv),
        "store_id": sql_literal(config.store_id),
        "cat_id": sql_literal(config.cat_id),
        "snap_column": sql_identifier(f"snap_{state}"),
    }


def content_hash(df: pd.DataFrame) -> str:
    """Hash table contents (not file bytes), so the hash survives Parquet writer upgrades."""
    row_hashes = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(row_hashes.tobytes()).hexdigest()


@dataclass(frozen=True)
class IngestResult:
    """Paths and summary of one successful ingest run."""

    processed_file: Path
    manifest_file: Path
    report: ValidationReport
    manifest: dict[str, Any]


def run_ingest(config: DataConfig, *, repo_root: Path | None = None) -> IngestResult:
    """Build ``sales.parquet`` and ``manifest.json`` from the raw CSVs.

    Raises ``IngestError`` for missing inputs and ``DataValidationError`` if checks fail;
    in both cases nothing is written.
    """
    # Imported lazily so validation, tests and the API never need DuckDB installed.
    try:
        import duckdb  # noqa: PLC0415
    except ImportError as error:
        raise IngestError("DuckDB is not installed; run `uv sync` first.") from error

    raw_files = [config.paths.sales_csv, config.paths.calendar_csv, config.paths.prices_csv]
    missing = [str(p) for p in raw_files if not p.is_file()]
    if missing:
        raise IngestError(
            "Missing raw files: "
            + ", ".join(missing)
            + ". Run `make download` (Kaggle) or `make data-synthetic`."
        )

    params = sql_params(config)
    log.info("ingest.start", extra={"store_id": config.store_id, "cat_id": config.cat_id})
    con = duckdb.connect(database=":memory:")
    try:
        for name in SQL_FILES:
            for statement in split_statements(render_sql(load_sql(name), params)):
                con.execute(statement)
        count_row = con.execute("SELECT count(DISTINCT item_id) FROM wide_scope").fetchone()
        if count_row is None:  # COUNT always returns a row; guard keeps the type checker honest
            raise IngestError("Could not count items in the raw scope.")
        raw_items = int(count_row[0])
        never_sold = [
            row[0]
            for row in con.execute(
                "SELECT item_id FROM stg_sales GROUP BY item_id HAVING max(sales) = 0 ORDER BY 1"
            ).fetchall()
        ]
        df = con.execute("SELECT * FROM sales_long ORDER BY item_id, d_num").df()

        report = validate_sales(
            df,
            store_id=config.store_id,
            cat_id=config.cat_id,
            first_date=config.first_date,
            last_date=config.last_date,
        )
        report.add(
            "raw_item_count",
            raw_items == config.expected_raw_items,
            f"{raw_items} items in raw scope, expected {config.expected_raw_items}",
        )
        report.raise_if_failed()

        config.paths.processed_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = config.paths.processed_file.with_suffix(".parquet.tmp")
        con.execute(
            f"COPY sales_long TO {sql_literal(tmp_file)} (FORMAT PARQUET, COMPRESSION ZSTD)"
        )
        tmp_file.replace(config.paths.processed_file)
    finally:
        con.close()

    repo = repo_root or find_repo_root()
    manifest: dict[str, Any] = {
        "opticast_version": __version__,
        "duckdb_version": duckdb.__version__,
        "created_at": datetime.now(tz=UTC).isoformat(),
        "scope": {"store_id": config.store_id, "cat_id": config.cat_id},
        "raw_items": raw_items,
        "items_after_first_sale_rule": int(df["item_id"].nunique()),
        "never_sold_items": never_sold,
        "rows": len(df),
        "raw_sha256": sha256_files(raw_files),
        "processed_file_sha256": sha256_file(config.paths.processed_file),
        "processed_content_sha256": content_hash(df),
        "config_sha256": sha256_file(repo / "configs" / "data.yaml"),
        "checks": [c.__dict__ for c in report.checks],
        "warnings": report.warnings,
        "stats": report.stats,
    }
    config.paths.manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    log.info(
        "ingest.done", extra={"rows": len(df), "items": manifest["items_after_first_sale_rule"]}
    )
    return IngestResult(
        processed_file=config.paths.processed_file,
        manifest_file=config.paths.manifest_file,
        report=report,
        manifest=manifest,
    )
