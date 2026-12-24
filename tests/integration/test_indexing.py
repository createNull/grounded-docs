from collections.abc import Sequence
from pathlib import Path
from typing import Any

import psycopg
import pytest

from grounded_docs.config import DatabaseSettings
from grounded_docs.domain.document import Strategy
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.retrieval.chunkers import chunk_fixed, chunk_sections
from grounded_docs.retrieval.embedder import DOCUMENT_PREFIX, Vector
from grounded_docs.retrieval.indexing import index_version
from grounded_docs.store import repository as repo
from grounded_docs.store.db import Conn, connect
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus" / "build"
VERSIONS = ("v1", "v2")


class BrokenEmbedder:
    model_id = "broken"

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        raise ConnectionError("the model is down")


@pytest.fixture
def stored(conn: Conn) -> Conn:
    for version in VERSIONS:
        repo.save_document(conn, PdfSource(CORPUS / f"docs-{version}.pdf", version).load(), "hash")
    return conn


def rows(conn: Conn) -> list[tuple[Any, ...]]:
    """ctid shows a delete and re-insert, which equal values would hide."""
    return conn.execute(
        "SELECT id, ctid::text, embedding::text, embedding_model FROM chunks ORDER BY id"
    ).fetchall()


def test_both_strategies_are_saved_with_their_embeddings(stored: Conn) -> None:
    document = repo.load_document(stored, "v1")
    assert document is not None
    made: dict[Strategy, int] = {
        "fixed": len(chunk_fixed(document)),
        "section": len(chunk_sections(document)),
    }
    fake = FakeEmbedder()

    assert index_version(stored, "v1", fake) == made

    assert repo.load_chunks(stored, "v1", "fixed") == chunk_fixed(document)
    assert repo.load_chunks(stored, "v1", "section") == chunk_sections(document)
    assert {row[3] for row in rows(stored)} == {"fake"}
    assert all(row[2] is not None for row in rows(stored))
    # Each chunk has the vector of its own text.
    pairs = stored.execute("SELECT text, embedding FROM chunks").fetchall()
    inputs = [DOCUMENT_PREFIX + text for text, _ in pairs]
    cached = repo.load_cached_embeddings(stored, "fake", inputs)
    assert [vector.to_list() for _, vector in pairs] == [cached[text] for text in inputs]


def test_indexing_the_corpus_again_makes_no_embedding_call(stored: Conn) -> None:
    first = FakeEmbedder()
    counts = [index_version(stored, version, first) for version in VERSIONS]
    assert first.calls > 0

    again = FakeEmbedder()
    assert [index_version(stored, version, again) for version in VERSIONS] == counts
    assert again.calls == 0
    assert all(row[2] is not None for row in rows(stored))


def test_a_failing_model_leaves_the_old_index(stored: Conn) -> None:
    index_version(stored, "v1", FakeEmbedder())
    before = rows(stored)

    with pytest.raises(ConnectionError):
        index_version(stored, "v1", BrokenEmbedder())

    assert rows(stored) == before


def test_an_ingest_waits_until_the_index_is_done(test_settings: DatabaseSettings) -> None:
    version = "index-lock-test"
    document = PdfSource(CORPUS / "docs-v1.pdf", version).load()

    class IngestsMeanwhile(FakeEmbedder):
        def embed(self, texts: Sequence[str]) -> list[Vector]:
            with connect(test_settings) as other:
                other.execute("SET lock_timeout = '100ms'")
                with pytest.raises(psycopg.errors.LockNotAvailable):
                    repo.save_document(other, document, "newer")
                other.rollback()
            return super().embed(texts)

    try:
        with connect(test_settings) as first:
            repo.save_document(first, document, "hash")
        with connect(test_settings) as conn:
            fake = IngestsMeanwhile()
            index_version(conn, version, fake)
            conn.rollback()
        assert fake.calls == 1
    finally:
        with connect(test_settings) as conn:
            conn.execute("DELETE FROM documents WHERE version = %s", (version,))


def test_unknown_version(conn: Conn) -> None:
    fake = FakeEmbedder()
    with pytest.raises(ValueError, match="v9"):
        index_version(conn, "v9", fake)
    assert fake.calls == 0
