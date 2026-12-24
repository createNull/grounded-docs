from typing import Any

import psycopg
import pytest
from alembic import command

from grounded_docs.config import DatabaseSettings
from grounded_docs.domain.document import Block, Chunk, Document, Section
from grounded_docs.retrieval.embedder import DIMENSION
from grounded_docs.store import repository as repo
from grounded_docs.store.db import Conn, open_connection
from tests.fakes import pad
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


def embedding_types(settings: DatabaseSettings) -> list[tuple[Any, ...]]:
    """The declared types with their dimension, which information_schema does not show."""
    with open_connection(settings) as conn:
        return conn.execute(
            "SELECT attrelid::regclass::text, format_type(atttypid, atttypmod) FROM pg_attribute"
            " WHERE attrelid IN ('chunks'::regclass, 'embedding_cache'::regclass)"
            " AND attname = 'embedding' ORDER BY 1"
        ).fetchall()


def test_the_embedding_columns_have_the_dimension_of_the_model(
    test_settings: DatabaseSettings,
) -> None:
    config = alembic_config(test_settings)
    pinned = [("chunks", f"vector({DIMENSION})"), ("embedding_cache", f"vector({DIMENSION})")]
    assert embedding_types(test_settings) == pinned

    command.downgrade(config, "0001")
    try:
        assert embedding_types(test_settings) == [
            ("chunks", "vector"),
            ("embedding_cache", "vector"),
        ]
    finally:
        command.upgrade(config, "head")

    assert embedding_types(test_settings) == pinned


@pytest.mark.parametrize("length", [DIMENSION - 1, DIMENSION + 1], ids=["shorter", "longer"])
def test_a_vector_of_another_length_is_rejected(conn: Conn, length: int) -> None:
    block = Block(kind="paragraph", text="Text.", page=1, hidden_suspect=False)
    section = Section(section_id="a", heading_path=("A",), blocks=(block,))
    repo.save_document(conn, Document(version="v1", sections=(section,)), "hash")
    chunk = Chunk(
        id="c",
        doc_version="v1",
        section_id="a",
        heading_path=("A",),
        page_start=1,
        page_end=1,
        strategy="fixed",
        text="Text.",
        hidden_suspect=False,
    )
    repo.save_chunks(conn, "v1", "fixed", [chunk])
    vector = [*pad(), 0.0][:length]

    with pytest.raises(psycopg.DataError, match="dimensions"):
        repo.save_chunk_embeddings(conn, "model", {"c": vector})
    with pytest.raises(psycopg.DataError, match="dimensions"):
        repo.save_cached_embeddings(conn, "model", {"text": vector})
