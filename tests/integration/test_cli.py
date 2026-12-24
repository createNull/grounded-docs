import hashlib
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from typer.testing import CliRunner

from grounded_docs.cli import app
from grounded_docs.config import DatabaseSettings
from grounded_docs.domain.document import Chunk
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.store import repository as repo
from grounded_docs.store.db import connect

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus" / "build"
VERSION = "cli-test"
runner = CliRunner()

Conn = psycopg.Connection[Any]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def cli_db(test_settings: DatabaseSettings, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The command reads POSTGRES_DB from the environment, so it writes to the test database."""
    monkeypatch.setenv("POSTGRES_DB", test_settings.db)
    yield
    with connect(test_settings) as conn:
        conn.execute("DELETE FROM documents WHERE version = %s", (VERSION,))


def snapshot(conn: Conn) -> tuple[list[Any], list[Any], list[Any]]:
    """Row versions (xmin, ctid) show a delete and re-insert, which equal values would hide."""
    documents = conn.execute(
        "SELECT version, file_sha256, xmin::text, ctid::text FROM documents WHERE version = %s",
        (VERSION,),
    ).fetchall()
    sections = conn.execute(
        "SELECT section_id, xmin::text, ctid::text FROM sections WHERE version = %s"
        " ORDER BY position",
        (VERSION,),
    ).fetchall()
    chunks = conn.execute(
        "SELECT id, xmin::text, ctid::text FROM chunks WHERE version = %s ORDER BY id",
        (VERSION,),
    ).fetchall()
    return documents, sections, chunks


def test_first_run_stores_the_document(cli_db: None, test_settings: DatabaseSettings) -> None:
    pdf = CORPUS / "docs-v1.pdf"
    expected = PdfSource(pdf, VERSION).load()

    result = runner.invoke(app, ["ingest", str(pdf), "--version", VERSION])

    assert result.exit_code == 0, result.output
    assert result.output == f"{VERSION}: ingested {len(expected.sections)} sections from {pdf}\n"
    with connect(test_settings) as conn:
        assert repo.load_document(conn, VERSION) == expected
        assert repo.load_file_sha256(conn, VERSION) == sha256(pdf)


def test_second_run_of_the_same_file_inserts_nothing(
    cli_db: None, test_settings: DatabaseSettings
) -> None:
    pdf = CORPUS / "docs-v1.pdf"
    first = runner.invoke(app, ["ingest", str(pdf), "--version", VERSION])
    assert first.exit_code == 0, first.output
    with connect(test_settings) as conn:
        loaded = repo.load_document(conn, VERSION)
        assert loaded is not None
        kept = Chunk(
            id=f"{VERSION}-0001",
            doc_version=VERSION,
            section_id=loaded.sections[0].section_id,
            heading_path=("Kept",),
            page_start=1,
            page_end=1,
            strategy="fixed",
            text="Kept between the runs.",
            hidden_suspect=False,
        )
        repo.save_chunks(conn, VERSION, "fixed", [kept])
    with connect(test_settings) as conn:
        before = snapshot(conn)

    second = runner.invoke(app, ["ingest", str(pdf), "--version", VERSION])

    assert second.exit_code == 0, second.output
    assert second.output == f"{VERSION}: unchanged, {pdf} is already stored\n"
    with connect(test_settings) as conn:
        assert snapshot(conn) == before
        assert repo.load_chunks(conn, VERSION, "fixed") == [kept]


def test_same_version_with_another_file_replaces_it(
    cli_db: None, test_settings: DatabaseSettings
) -> None:
    first_pdf = CORPUS / "docs-v1.pdf"
    second_pdf = CORPUS / "docs-v2.pdf"
    runner.invoke(app, ["ingest", str(first_pdf), "--version", VERSION])
    expected = PdfSource(second_pdf, VERSION).load()

    result = runner.invoke(app, ["ingest", str(second_pdf), "--version", VERSION])

    assert result.exit_code == 0, result.output
    assert result.output == (
        f"{VERSION}: replaced with {len(expected.sections)} sections from {second_pdf}\n"
    )
    with connect(test_settings) as conn:
        assert repo.load_document(conn, VERSION) == expected
        assert repo.load_file_sha256(conn, VERSION) == sha256(second_pdf)


def test_failed_replacement_keeps_the_stored_version(
    cli_db: None, test_settings: DatabaseSettings, tmp_path: Path
) -> None:
    stored = runner.invoke(app, ["ingest", str(CORPUS / "docs-v1.pdf"), "--version", VERSION])
    assert stored.exit_code == 0, stored.output
    with connect(test_settings) as conn:
        before = snapshot(conn)
    broken = tmp_path / "broken.pdf"
    broken.write_bytes(b"not a pdf")

    result = runner.invoke(app, ["ingest", str(broken), "--version", VERSION])

    assert (result.exit_code, result.output) == (1, "")
    with connect(test_settings) as conn:
        assert snapshot(conn) == before
