import hashlib
import json
import re
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from typer.testing import CliRunner

from grounded_docs import answering
from grounded_docs.cli import _shown, app
from grounded_docs.config import DatabaseSettings
from grounded_docs.domain.document import (
    Block,
    Chunk,
    Document,
    SearchMode,
    Section,
    Strategy,
)
from grounded_docs.evals.cases import EvalCase, EvalFact, EvalSet
from grounded_docs.evals.results import read_records
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.llm.base import ToolCall
from grounded_docs.retrieval.embedder import MODEL_ID, QUERY_PREFIX
from grounded_docs.retrieval.search import search
from grounded_docs.store import repository as repo
from grounded_docs.store.db import connect
from tests.fakes import FakeEmbedder, FakeProvider, reply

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

    assert (result.exit_code, result.stdout) == (1, "")
    assert result.stderr.startswith(f"error: {broken}: not a readable PDF: ")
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
    monkeypatch.setattr("grounded_docs.answering.OllamaEmbedder", make)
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


@pytest.fixture
def agent_settings(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Set and not only cleared, because the command also reads the developer's `.env`."""
    monkeypatch.setenv("GDOCS_AGENT_MODEL", "ask-test-model")
    monkeypatch.setenv("GDOCS_CHUNKER", "fixed")
    monkeypatch.setenv("GDOCS_RETRIEVAL", "hybrid")
    monkeypatch.setenv("GDOCS_MAX_TOKENS", "100000")
    monkeypatch.setenv("GDOCS_MAX_SECONDS", "300")
    monkeypatch.setenv("GDOCS_VALIDATOR", "off")
    monkeypatch.setenv("GDOCS_VALIDATOR_MODEL", "validator-test-model")
    monkeypatch.setenv("GDOCS_VALIDATOR_PROMPT", "validator.v1.md")
    monkeypatch.setenv("GDOCS_TRACE_DIR", str(tmp_path / "traces"))


def test_ask_answers_from_the_indexed_version(
    indexed: None,
    test_settings: DatabaseSettings,
    agent_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with connect(test_settings) as conn:
        document = repo.load_document(conn, VERSION)
    assert document is not None
    section = next(found for found in document.sections if found.blocks)
    quote = section.blocks[0].text
    search_call = ToolCall(name="search_docs", arguments={"query": QUERY, "version": VERSION})
    draft = {
        "claims": [
            {
                "text": "Something is in the docs.",
                "citations": [{"section_id": section.section_id, "quote": quote}],
            }
        ],
        "status": "answered",
        "answer_text": "It is.",
    }
    script = [reply("", search_call), reply("DONE"), reply(json.dumps(draft))]
    monkeypatch.setattr(
        answering, "OllamaProvider", lambda model_id, **_: FakeProvider(script, model_id)
    )

    result = runner.invoke(app, ["ask", "Is it there?", "--version", VERSION])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[:3] == ["status: answered", "", "answer:"]
    assert lines[3] == "   | It is."
    assert lines[5] == "1. Something is in the docs."
    assert lines[6] == f"   {VERSION}, page {section.blocks[0].page}, {section.section_id}"
    assert lines[7:] == [f"   | {line}" for line in quote.split("\n")] + ["", lines[-1]]
    assert re.fullmatch(r"30 input and 15 output tokens, \d+\.\d s, ask-test-model", lines[-1])


def test_ask_with_the_validator_prints_only_checked_claims(
    indexed: None,
    test_settings: DatabaseSettings,
    agent_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GDOCS_VALIDATOR", "on")
    with connect(test_settings) as conn:
        document = repo.load_document(conn, VERSION)
    assert document is not None
    section = next(found for found in document.sections if found.blocks)
    cited = [{"section_id": section.section_id, "quote": section.blocks[0].text}]
    search_call = ToolCall(name="search_docs", arguments={"query": QUERY, "version": VERSION})
    draft = {
        "claims": [{"text": "Something is in the docs.", "citations": cited}],
        "status": "answered",
        "answer_text": "Unchecked words.",
    }
    scripts = {
        "ask-test-model": [reply("", search_call), reply("DONE"), reply(json.dumps(draft))],
        "validator-test-model": [reply('{"reason": "It does.", "supported": true}')],
    }
    monkeypatch.setattr(
        answering, "OllamaProvider", lambda model_id, **_: FakeProvider(scripts[model_id], model_id)
    )

    result = runner.invoke(app, ["ask", "Is it there?", "--version", VERSION])

    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[:4] == ["status: answered", "", "answer:", "   | Something is in the docs."]
    assert "Unchecked" not in result.output
    assert re.fullmatch(r"40 input and 20 output tokens, \d+\.\d s, ask-test-model", lines[-1])


def test_ask_of_an_unknown_version_is_a_usage_error(
    cli_db: None,
    fake_model: list[str],
    agent_settings: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    search_call = ToolCall(name="search_docs", arguments={"query": QUERY, "version": "v9"})
    monkeypatch.setattr(
        answering,
        "OllamaProvider",
        lambda model_id, **_: FakeProvider([reply("", search_call)], model_id),
    )

    result = runner.invoke(app, ["ask", "Is it there?", "--version", "v9"])

    words = unboxed(result.output)
    assert result.exit_code == 2
    assert "unknown_version" in words
    assert "Traceback" not in words


DIFF_VERSIONS = (f"{VERSION}-old", f"{VERSION}-new")


def _two_sections(version: str, days: int) -> Document:
    texts = {"ferns": f"Ferns are watered every {days} days.", "moss": "Moss is soft."}
    sections = tuple(
        Section(
            section_id=name,
            heading_path=(name,),
            blocks=(Block(kind="paragraph", text=text, page=1, hidden_suspect=False),),
        )
        for name, text in texts.items()
    )
    return Document(version=version, sections=sections)


@pytest.fixture
def two_versions(
    cli_db: None, fake_model: list[str], test_settings: DatabaseSettings
) -> Iterator[tuple[Document, Document]]:
    old, new = (_two_sections(v, days) for v, days in zip(DIFF_VERSIONS, (3, 5), strict=True))
    with connect(test_settings) as conn:
        for document in (old, new):
            repo.save_document(conn, document, "0" * 64)
    for version in DIFF_VERSIONS:
        indexed_run = runner.invoke(app, ["index", "--version", version])
        assert indexed_run.exit_code == 0, indexed_run.output
    yield old, new
    with connect(test_settings) as conn:
        conn.execute("DELETE FROM documents WHERE version = ANY(%s)", (list(DIFF_VERSIONS),))


def _diff_args(*more: str) -> list[str]:
    return ["diff", "--from", DIFF_VERSIONS[0], "--to", DIFF_VERSIONS[1], *more]


def _script(document: Document, section_id: str) -> list[Any]:
    (found,) = [s for s in document.sections if s.section_id == section_id]
    cited = [{"section_id": section_id, "quote": found.text}]
    draft = {
        "claims": [{"text": "A claim.", "citations": cited}],
        "status": "answered",
        "answer_text": "It is.",
    }
    arguments = {"query": section_id, "version": document.version}
    search_call = ToolCall(name="search_docs", arguments=dict(arguments))
    return [reply("", search_call), reply("DONE"), reply(json.dumps(draft))]


def test_diff_without_questions_names_the_changed_section(
    two_versions: tuple[Document, Document],
) -> None:
    result = runner.invoke(app, _diff_args())

    old, new = DIFF_VERSIONS
    assert (result.exit_code, result.output) == (
        0,
        f"{old} to {new}: 1 of 2 sections differ\n\nchanged  ferns\n",
    )


def test_diff_answers_the_questions_from_both_stored_versions(
    two_versions: tuple[Document, Document],
    agent_settings: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    scripts = [_script(document, name) for name in ("ferns", "moss") for document in two_versions]
    monkeypatch.setattr(
        answering, "OllamaProvider", lambda model_id, **_: FakeProvider(scripts.pop(0), model_id)
    )
    questions = tmp_path / "questions.json"
    entries = [
        {"id": "Q-1", "question": "How often?", "sections": ["ferns"]},
        {"id": "Q-2", "question": "How soft?", "sections": ["moss"]},
    ]
    questions.write_text(json.dumps(entries), encoding="utf-8")

    result = runner.invoke(app, _diff_args("--questions", str(questions)))

    assert result.exit_code == 0, result.output
    assert "Q-1 changed: How often?" in result.output
    assert "Q-2 unchanged: How soft?" in result.output
    assert "control questions: changed 0 of 1" in result.output
    assert scripts == []


def _eval_cases(path: Path, document: Document, passage: str) -> str:
    """One invented case about the section "ferns" of a stored version."""
    fact = EvalFact(
        id="F-901",
        version=document.version,
        section_id="ferns",
        passage=passage,
        value="3",
        unit="days",
    )
    case = EvalCase(
        question_id="Q-901",
        version=document.version,
        question="How often are the ferns watered?",
        type="single_hop",
        split="dev",
        suites=("smoke",),
        expected_status="answered",
        gold_fact_ids=(fact.id,),
    )
    made = EvalSet(facts=(fact,), canaries=(), cases=(case,))
    path.write_text(made.model_dump_json(), encoding="utf-8")
    return str(path)


def test_eval_scores_an_answer_from_the_stored_version(
    two_versions: tuple[Document, Document],
    agent_settings: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    old, _ = two_versions
    script = _script(old, "ferns")
    monkeypatch.setattr(
        answering, "OllamaProvider", lambda model_id, **_: FakeProvider(script, model_id)
    )
    cases = _eval_cases(tmp_path / "cases.json", old, "Ferns are watered every 3 days.")
    out = tmp_path / "out.jsonl"

    result = runner.invoke(app, ["eval", cases, "--out", str(out)])

    assert result.exit_code == 0, result.output
    (record,) = read_records(out.read_text(encoding="utf-8"))
    assert record.metrics["retrieved_gold_at_5"] is True
    assert record.metrics["status_correct"] is True
    assert record.metrics["unsupported_claims"] == 0
    assert record.metrics["answer_correct"] is False  # "It is." has no value


def test_eval_of_a_stale_version_asks_nothing(
    two_versions: tuple[Document, Document],
    agent_settings: None,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def refuse(model_id: str, **_: object) -> None:
        raise AssertionError("no model may be made")

    monkeypatch.setattr(answering, "OllamaProvider", refuse)
    _, new = two_versions  # it says 5 days
    cases = _eval_cases(tmp_path / "cases.json", new, "Ferns are watered every 3 days.")
    out = tmp_path / "out.jsonl"

    result = runner.invoke(app, ["eval", cases, "--out", str(out)])

    assert result.exit_code == 1
    assert "run `gdocs ingest` and `gdocs index`" in result.output
    assert not out.exists()
