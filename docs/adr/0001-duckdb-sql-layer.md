# ADR 0001: DuckDB for the SQL layer

- Status: accepted
- Date: 2026-12-10

## Context

The raw M5 sales file is wide (one column per day, about 1,941 columns, ~120 MB). The project
brief asks for SQL-based extraction and transformation, and every number must be reproducible
after the Azure credit ends.

## Decision

Use DuckDB, embedded in-process, with the transformation written as plain `.sql` files in
`src/opticast/data/sql/`. Python only renders quoted values into the templates, runs them,
validates the result and writes Parquet.

## Consequences

- No database server to run or pay for; the pipeline works offline and in CI.
- `UNPIVOT` turns wide to long in one statement; filtering to the study scope first means
  only about 1,437 rows are unpivoted instead of 30,490.
- Validation is implemented in pandas, independently of the SQL, and an integration test
  compares the SQL output with a separate pandas implementation of the same transformation.
- If the project later moves to a warehouse (for example Azure SQL or Postgres), the SQL is
  mostly portable; `read_csv` and `UNPIVOT … ON COLUMNS(…)` are DuckDB-specific.

## Alternatives considered

- pandas only: simpler, but the brief explicitly asks for SQL, and the SQL is easier to review.
- PostgreSQL: realistic, but needs a running server and loading steps for no analytical gain here.
