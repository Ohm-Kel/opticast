from __future__ import annotations

import re

import pytest

from opticast.config import DataConfig
from opticast.data.ingest import (
    SQL_FILES,
    IngestError,
    load_sql,
    render_sql,
    split_statements,
    sql_identifier,
    sql_literal,
    sql_params,
)


def test_literal_escapes_quotes() -> None:
    assert sql_literal("it's") == "'it''s'"


@pytest.mark.parametrize("bad", ["snap_CA; DROP TABLE x", "1abc", "a b", 'x"'])
def test_identifier_rejects_unsafe_names(bad: str) -> None:
    with pytest.raises(IngestError):
        sql_identifier(bad)


def test_render_requires_every_placeholder() -> None:
    with pytest.raises(IngestError, match="cat_id"):
        render_sql("WHERE cat_id = {{cat_id}}", {})


def test_split_statements_drops_comments() -> None:
    script = "-- header\nSELECT 1;\n\n-- only a comment;\nSELECT 2;\n"
    assert split_statements(script) == ["SELECT 1", "SELECT 2"]


def test_packaged_sql_renders_completely(synthetic_dataset: DataConfig) -> None:
    params = sql_params(synthetic_dataset)
    for name in SQL_FILES:
        rendered = render_sql(load_sql(name), params)
        assert not re.search(r"\{\{|\}\}", rendered)
        assert split_statements(rendered)


def test_snap_column_follows_store_state(synthetic_dataset: DataConfig) -> None:
    assert sql_params(synthetic_dataset)["snap_column"] == '"snap_CA"'
