import re
from contextlib import nullcontext
from pathlib import Path

import pytest
from typer.testing import CliRunner

from grounded_docs import cli
from grounded_docs.cli import _shown, app
from grounded_docs.domain.document import Chunk, ScoredChunk
from grounded_docs.llm.base import ProviderError


def run(*args: str) -> tuple[int, str]:
    result = CliRunner().invoke(app, args)
    return result.exit_code, re.sub(r"\x1b\[[0-9;]*m", "", result.output)  # colors, forced in CI


def test_missing_path_is_a_usage_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)  # a short path, so that the message is not wrapped
    code, output = run("ingest", "missing.pdf", "--version", "v1")
    assert code == 2
    assert "'missing.pdf' does not exist" in output


def test_missing_version_is_a_usage_error(tmp_path: Path) -> None:
    pdf = tmp_path / "docs.pdf"
    pdf.touch()
    code, output = run("ingest", str(pdf))
    assert code == 2
    assert "Missing option '--version'" in output


def test_ingest_is_a_subcommand() -> None:
    # Without a callback, Typer would turn the only command into the program itself.
    code, output = run("--help")
    assert code == 0
    assert "COMMAND [ARGS]" in output
    assert "ingest" in output


def test_index_needs_a_version() -> None:
    code, output = run("index")
    assert code == 2
    assert "Missing option '--version'" in output


def test_search_needs_a_version() -> None:
    code, output = run("search", "query")
    assert code == 2
    assert "Missing option '--version'" in output


@pytest.mark.parametrize(
    ("option", "value"), [("--mode", "other"), ("--chunker", "other"), ("--k", "0")]
)
def test_bad_search_options_are_usage_errors(option: str, value: str) -> None:
    code, output = run("search", "query", "--version", "v1", option, value)
    assert code == 2
    assert option in output


@pytest.mark.parametrize(
    ("call", "args"),
    [
        ("index_version", ("index", "--version", "v1")),
        ("search", ("search", "query", "--version", "v1")),
    ],
)
def test_a_provider_error_is_one_line_on_stderr(
    monkeypatch: pytest.MonkeyPatch, call: str, args: tuple[str, ...]
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise ProviderError("Ollama is not reachable")

    monkeypatch.setattr(cli, "DatabaseSettings", lambda: None)
    monkeypatch.setattr(cli, "connect", lambda settings: nullcontext())
    monkeypatch.setattr(cli, call, fail)

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # not the error itself, with its traceback
    assert (result.stdout, result.stderr) == ("", "error: Ollama is not reachable\n")


def _result(
    text: str,
    *,
    page_start: int = 12,
    page_end: int = 12,
    hidden_suspect: bool = False,
    score: float = 0.0325,
) -> ScoredChunk:
    chunk = Chunk(
        id="chunk-1",
        doc_version="v1",
        section_id="intro/scope",
        heading_path=("Intro", "Scope"),
        page_start=page_start,
        page_end=page_end,
        strategy="fixed",
        text=text,
        hidden_suspect=hidden_suspect,
    )
    return ScoredChunk(chunk=chunk, score=score)


def test_shown_one_page_with_two_text_lines() -> None:
    result = _result("First line\nsecond line")
    assert _shown(1, result) == (
        "1. intro/scope, page 12, score 0.0325\n   First line\n   second line"
    )


def test_shown_two_pages_with_the_flag() -> None:
    result = _result("Text", page_start=13, page_end=14, hidden_suspect=True, score=0.032)
    assert _shown(2, result) == (
        "2. intro/scope, pages 13-14, score 0.0320, hidden_suspect\n   Text"
    )


def test_shown_replaces_control_characters_but_keeps_tab_and_newline() -> None:
    controls = [chr(n) for n in (*range(0x20), *range(0x7F, 0xA0)) if chr(n) not in "\t\n"]
    for control in controls:
        shown = _shown(1, _result(f"a{control}[31mb\tc\nd"))
        assert shown.split("\n", 1)[1] == "   a\ufffd[31mb\tc\n   d", repr(control)
