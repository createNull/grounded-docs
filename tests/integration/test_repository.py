from pathlib import Path
from typing import Any, Literal

import psycopg
import pytest

from grounded_docs.config import DatabaseSettings
from grounded_docs.domain.document import Block, Chunk, Document, Section, Strategy
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.store import repository as repo
from grounded_docs.store.db import connect
from tests.fakes import pad

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus" / "build"

Conn = psycopg.Connection[Any]


def section(section_id: str, text: str = "Some text.") -> Section:
    block = Block(kind="paragraph", text=text, page=1, hidden_suspect=False)
    return Section(section_id=section_id, heading_path=(section_id,), blocks=(block,))


def document(version: str, *section_ids: str) -> Document:
    return Document(version=version, sections=tuple(section(i) for i in section_ids))


def chunk(
    chunk_id: str,
    section_id: str = "alpha",
    strategy: Strategy = "fixed",
    version: str = "v1",
    text: str = "Some text.",
) -> Chunk:
    return Chunk(
        id=chunk_id,
        doc_version=version,
        section_id=section_id,
        heading_path=("Top", section_id),
        page_start=1,
        page_end=2,
        strategy=strategy,
        text=text,
        hidden_suspect=True,
    )


@pytest.fixture
def saved(conn: Conn) -> Conn:
    """v1 with sections in an order that is not alphabetical."""
    repo.save_document(conn, document("v1", "zulu", "alpha"), "hash-1")
    return conn


def count(conn: Conn, table: Literal["sections", "chunks"], version: str) -> int:
    query = {
        "sections": "SELECT count(*) FROM sections WHERE version = %s",
        "chunks": "SELECT count(*) FROM chunks WHERE version = %s",
    }[table]
    row = conn.execute(query, (version,)).fetchone()
    assert row is not None
    return int(row[0])


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_corpus_document_round_trip(conn: Conn, version: str) -> None:
    loaded = PdfSource(CORPUS / f"docs-{version}.pdf", version).load()
    repo.save_document(conn, loaded, "hash")
    assert repo.load_document(conn, version) == loaded


def test_unknown_version_loads_nothing(conn: Conn) -> None:
    assert repo.load_document(conn, "v9") is None
    assert repo.load_file_sha256(conn, "v9") is None
    assert repo.load_chunks(conn, "v9", "fixed") == []


def test_load_section(saved: Conn) -> None:
    assert repo.load_section(saved, "v1", "alpha") == section("alpha")
    assert repo.load_section(saved, "v1", "missing") is None
    assert repo.load_section(saved, "v9", "alpha") is None


def test_load_versions_in_byte_order(conn: Conn) -> None:
    assert repo.load_versions(conn) == []
    for version in ("v2", "v10", "v1"):
        repo.save_document(conn, document(version, "alpha"), "hash")
    assert repo.load_versions(conn) == ["v1", "v10", "v2"]


def test_replacing_a_version_drops_its_old_rows_only(saved: Conn) -> None:
    other = document("v2", "alpha")
    repo.save_document(saved, other, "hash-2")
    repo.save_chunks(saved, "v1", "fixed", [chunk("a")])
    repo.save_chunks(saved, "v2", "fixed", [chunk("b", version="v2")])

    replacement = document("v1", "bravo")
    repo.save_document(saved, replacement, "hash-3")

    assert repo.load_document(saved, "v1") == replacement
    assert repo.load_file_sha256(saved, "v1") == "hash-3"
    assert count(saved, "sections", "v1") == 1
    assert count(saved, "chunks", "v1") == 0
    assert repo.load_document(saved, "v2") == other
    assert repo.load_file_sha256(saved, "v2") == "hash-2"
    assert count(saved, "chunks", "v2") == 1


def test_failed_save_leaves_the_old_version(saved: Conn) -> None:
    repo.save_chunks(saved, "v1", "fixed", [chunk("a")])
    # Postgres rejects NUL, so the second section fails after the old version was deleted.
    broken = Document(version="v1", sections=(section("new"), section("bad", "\x00")))

    with pytest.raises(psycopg.DataError):
        repo.save_document(saved, broken, "hash-broken")

    assert repo.load_document(saved, "v1") == document("v1", "zulu", "alpha")
    assert repo.load_file_sha256(saved, "v1") == "hash-1"
    assert repo.load_chunks(saved, "v1", "fixed") == [chunk("a")]


def test_nothing_is_committed_for_the_caller(test_settings: DatabaseSettings) -> None:
    # A fresh connection is idle, where a bare conn.transaction() would commit.
    with connect(test_settings) as fresh:
        repo.save_document(fresh, document("uncommitted", "alpha"), "hash")
        fresh.rollback()
        repo.save_cached_embeddings(fresh, "uncommitted", {"text": pad(1.0)})
        fresh.rollback()
        assert repo.load_document(fresh, "uncommitted") is None
        assert repo.load_cached_embeddings(fresh, "uncommitted", ["text"]) == {}


def test_chunks_round_trip_in_section_order(saved: Conn) -> None:
    chunks = [chunk("a-1"), chunk("a-2"), chunk("b", "zulu")]
    repo.save_chunks(saved, "v1", "fixed", [chunks[1], chunks[0], chunks[2]])
    assert repo.load_chunks(saved, "v1", "fixed") == [chunks[2], chunks[0], chunks[1]]


def test_chunk_ids_are_ordered_as_python_orders_them(saved: Conn) -> None:
    ids = ["a-1", "B-1", "a_1", "a-10"]
    repo.save_chunks(saved, "v1", "fixed", [chunk(i) for i in ids])
    assert [c.id for c in repo.load_chunks(saved, "v1", "fixed")] == sorted(ids)


def test_save_chunks_replaces_one_strategy(saved: Conn) -> None:
    repo.save_chunks(saved, "v1", "fixed", [chunk("old")])
    repo.save_chunks(saved, "v1", "section", [chunk("kept", strategy="section")])
    repo.save_chunks(saved, "v1", "fixed", [chunk("new")])
    assert repo.load_chunks(saved, "v1", "fixed") == [chunk("new")]
    assert repo.load_chunks(saved, "v1", "section") == [chunk("kept", strategy="section")]


@pytest.mark.parametrize(
    "wrong", [chunk("x", version="v2"), chunk("x", strategy="section")], ids=["version", "strategy"]
)
def test_mismatched_chunk_is_rejected(saved: Conn, wrong: Chunk) -> None:
    repo.save_chunks(saved, "v1", "fixed", [chunk("old")])
    with pytest.raises(ValueError, match="chunk x is for"):
        repo.save_chunks(saved, "v1", "fixed", [chunk("new"), wrong])
    assert repo.load_chunks(saved, "v1", "fixed") == [chunk("old")]


@pytest.mark.parametrize(
    ("strategy", "page_start"), [("other", 1), ("fixed", 3)], ids=["strategy", "page order"]
)
def test_check_constraints(saved: Conn, strategy: str, page_start: int) -> None:
    with pytest.raises(psycopg.errors.CheckViolation):
        saved.execute(
            "INSERT INTO chunks (id, version, section_id, strategy, heading_path,"
            " page_start, page_end, text, hidden_suspect)"
            " VALUES ('x', 'v1', 'alpha', %s, '{a}', %s, 2, 't', false)",
            (strategy, page_start),
        )


def test_full_text_column_matches_stems(saved: Conn) -> None:
    text = "The servers were retrying failed connections."
    repo.save_chunks(saved, "v1", "fixed", [chunk("a", text=text), chunk("b")])
    rows = saved.execute(
        "SELECT id FROM chunks WHERE search @@ to_tsquery('english', 'retry & connect')"
    ).fetchall()
    assert rows == [("a",)]


def test_chunk_embeddings_are_stored(saved: Conn) -> None:
    repo.save_chunks(saved, "v1", "fixed", [chunk("a"), chunk("b")])
    repo.save_chunk_embeddings(saved, "model-a", {"a": pad(0.1, -2.5, 3.0)})
    rows = saved.execute("SELECT id, embedding, embedding_model FROM chunks ORDER BY id").fetchall()
    assert rows[0][1].to_list() == pytest.approx(pad(0.1, -2.5, 3.0), rel=1e-6)
    assert [(row[0], row[2]) for row in rows] == [("a", "model-a"), ("b", None)]
    assert rows[1][1] is None


def test_unknown_chunk_id_changes_nothing(saved: Conn) -> None:
    repo.save_chunks(saved, "v1", "fixed", [chunk("a")])
    with pytest.raises(ValueError, match="unknown chunk id: missing"):
        repo.save_chunk_embeddings(saved, "model-a", {"a": pad(1.0), "missing": pad(2.0)})
    assert saved.execute("SELECT embedding FROM chunks").fetchall() == [(None,)]


def test_embedding_cache(conn: Conn) -> None:
    repo.save_cached_embeddings(conn, "model-a", {"one": pad(0.1, 0.2), "two": pad(0.3, 0.4)})

    hits = repo.load_cached_embeddings(conn, "model-a", ["one", "three"])
    assert hits.keys() == {"one"}
    assert hits["one"] == pytest.approx(pad(0.1, 0.2), rel=1e-6)
    assert repo.load_cached_embeddings(conn, "model-b", ["one"]) == {}

    repo.save_cached_embeddings(conn, "model-b", {"one": pad(9.0, 9.0)})
    repo.save_cached_embeddings(conn, "model-a", {"one": pad(0.5, 0.6)})
    assert repo.load_cached_embeddings(conn, "model-b", ["one"]) == {"one": pad(9.0, 9.0)}
    assert repo.load_cached_embeddings(conn, "model-a", ["one"])["one"] == hits["one"]
