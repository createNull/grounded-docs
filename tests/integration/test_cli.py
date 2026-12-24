import hashlib
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from typer.testing import CliRunner

from grounded_docs.cli import _shown, app
from grounded_docs.config import DatabaseSettings
from grounded_docs.domain.document import Chunk, SearchMode, Strategy
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.retrieval.embedder import MODEL_ID, QUERY_PREFIX
from grounded_docs.retrieval.search import search
from grounded_docs.store import repository as repo
from grounded_docs.store.db import connect
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus" / "build"
VERSION = "cli-test"
FAKE_MODEL = "cli-test-fake"
runner = CliRunner()

Conn = psycopg.Connection[Any]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unboxed(output: str) -> str:
    """The message of a usage error: boxed and wrapped, so joined back to one line."""
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output)  # colors, forced in CI
    return " ".join(plain.replace("\u2502", " ").split())


@pytest.fixture
def cli_db(test_settings: DatabaseSettings, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """The command reads POSTGRES_DB from the environment, so it writes to the test database."""
    monkeypatch.setenv("POSTGRES_DB", test_settings.db)
    yield
    with connect(test_settings) as conn:
        conn.execute("DELETE FROM documents WHERE version = %s", (VERSION,))
        conn.execute("DELETE FROM embedding_cache WHERE model_id = %s", (FAKE_MODEL,))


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


@pytest.fixture
def fake_model(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Replaces the Ollama adapter; returns the model IDs that the command asked for."""
    asked: list[str] = []

    def make(model_id: str, on_tokens: Callable[[int], None] | None = None) -> FakeEmbedder:
        asked.append(model_id)
        return FakeEmbedder(FAKE_MODEL, on_tokens)

    monkeypatch.setattr("grounded_docs.cli.OllamaEmbedder", make)
    return asked


def test_index_saves_chunks_and_a_second_run_embeds_nothing(
    cli_db: None, test_settings: DatabaseSettings, fake_model: list[str]
) -> None:
    ingested = runner.invoke(app, ["ingest", str(CORPUS / "docs-v1.pdf"), "--version", VERSION])
    assert ingested.exit_code == 0, ingested.output

    first = runner.invoke(app, ["index", "--version", VERSION])
    second = runner.invoke(app, ["index", "--version", VERSION])

    assert first.exit_code == 0, first.output
    assert second.exit_code == 0, second.output
    with connect(test_settings) as conn:
        fixed = len(repo.load_chunks(conn, VERSION, "fixed"))
        section = len(repo.load_chunks(conn, VERSION, "section"))
    assert fixed and section
    counts = f"{VERSION}: indexed {fixed} fixed and {section} section chunks"
    tokens = re.fullmatch(rf"{counts}, (\d+) tokens embedded\n", first.output)
    assert tokens is not None, first.output
    assert int(tokens[1]) > fixed + section
    assert second.output == f"{counts}, 0 tokens embedded\n"
    assert fake_model == [MODEL_ID, MODEL_ID]


def test_index_of_an_unknown_version_is_a_usage_error(cli_db: None, fake_model: list[str]) -> None:
    result = runner.invoke(app, ["index", "--version", "v9"])

    words = unboxed(result.output)
    assert result.exit_code == 2
    assert "v9 is not stored" in words
    assert "gdocs ingest" in words
    assert "Traceback" not in words


QUERY = "data"  # a word of many sections


@pytest.fixture
def indexed(cli_db: None, fake_model: list[str]) -> None:
    ingested = runner.invoke(app, ["ingest", str(CORPUS / "docs-v1.pdf"), "--version", VERSION])
    assert ingested.exit_code == 0, ingested.output
    result = runner.invoke(app, ["index", "--version", VERSION])
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    ("args", "mode", "strategy", "k"),
    [
        pytest.param([], "keyword", "section", 5, id="defaults-from-settings"),
        pytest.param(
            ["--mode", "vector", "--chunker", "fixed", "--k", "2"],
            "vector",
            "fixed",
            2,
            id="options-win",
        ),
        pytest.param(
            ["--mode", "hybrid", "--chunker", "section"], "hybrid", "section", 5, id="hybrid"
        ),
    ],
)
def test_search_prints_what_the_search_function_returns(
    indexed: None,
    fake_model: list[str],
    test_settings: DatabaseSettings,
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    mode: SearchMode,
    strategy: Strategy,
    k: int,
) -> None:
    monkeypatch.setenv("GDOCS_RETRIEVAL", "keyword")
    monkeypatch.setenv("GDOCS_CHUNKER", "section")
    with connect(test_settings) as conn:
        results = search(
            conn,
            FakeEmbedder(FAKE_MODEL),
            QUERY,
            version=VERSION,
            strategy=strategy,
            mode=mode,
            k=k,
        )
    assert len(results) == k

    result = runner.invoke(app, ["search", QUERY, "--version", VERSION, *args])

    header = f"{VERSION}: {mode} search in {strategy} chunks"
    blocks = [header, *(f"\n{_shown(rank, found)}" for rank, found in enumerate(results, 1))]
    assert (result.exit_code, result.output) == (0, "\n".join(blocks) + "\n")
    assert fake_model == [MODEL_ID, MODEL_ID]  # the index and the search


def test_search_keeps_the_vector_of_the_query(
    indexed: None, test_settings: DatabaseSettings
) -> None:
    args = ["search", QUERY, "--version", VERSION, "--mode", "vector", "--chunker", "fixed"]
    result = runner.invoke(app, args)

    assert result.exit_code == 0, result.output
    text = QUERY_PREFIX + QUERY
    with connect(test_settings) as conn:
        assert list(repo.load_cached_embeddings(conn, FAKE_MODEL, [text])) == [text]


def test_search_for_a_missing_word_finds_nothing(
    indexed: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_RETRIEVAL", "keyword")
    monkeypatch.setenv("GDOCS_CHUNKER", "fixed")

    result = runner.invoke(app, ["search", "zzqxnotaword", "--version", VERSION])

    assert (result.exit_code, result.output) == (
        0,
        f"{VERSION}: keyword search in fixed chunks found nothing\n",
    )


def test_search_of_a_version_that_is_not_indexed_is_a_usage_error(
    cli_db: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_RETRIEVAL", "keyword")
    monkeypatch.setenv("GDOCS_CHUNKER", "fixed")
    ingested = runner.invoke(app, ["ingest", str(CORPUS / "docs-v1.pdf"), "--version", VERSION])
    assert ingested.exit_code == 0, ingested.output

    result = runner.invoke(app, ["search", QUERY, "--version", VERSION])

    words = unboxed(result.output)
    assert result.exit_code == 2
    assert f"{VERSION} has no index for fixed chunks" in words
    assert "gdocs index" in words
    assert "Traceback" not in words
