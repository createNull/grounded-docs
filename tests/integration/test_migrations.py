from typing import Any

import pytest
from alembic import command

from grounded_docs.config import DatabaseSettings
from grounded_docs.store.db import open_connection
from tests.integration.conftest import alembic_config

pytestmark = pytest.mark.integration


def schema(settings: DatabaseSettings) -> list[tuple[Any, ...]]:
    """Columns, indexes and constraints of the public schema."""
    with open_connection(settings) as conn:
        return conn.execute(
            "SELECT 'column', table_name::text, column_name::text, data_type::text"
            "  FROM information_schema.columns WHERE table_schema = 'public'"
            " UNION ALL SELECT 'index', tablename::text, indexname::text, indexdef"
            "  FROM pg_indexes WHERE schemaname = 'public'"
            " UNION ALL SELECT 'constraint', conrelid::regclass::text, conname::text,"
            "  pg_get_constraintdef(oid) FROM pg_constraint"
            "  WHERE connamespace = 'public'::regnamespace"
            " ORDER BY 1, 2, 3"
        ).fetchall()


def test_down_and_up_again_gives_the_same_schema(test_settings: DatabaseSettings) -> None:
    config = alembic_config(test_settings)
    before = schema(test_settings)
    tables = {row[1] for row in before if row[0] == "column"}
    assert {"documents", "sections", "chunks", "embedding_cache"} <= tables

    command.downgrade(config, "base")
    try:
        assert {row[1] for row in schema(test_settings)} <= {"alembic_version"}
    finally:
        command.upgrade(config, "head")

    assert schema(test_settings) == before
