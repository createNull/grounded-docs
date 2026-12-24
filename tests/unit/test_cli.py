import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from grounded_docs.cli import app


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
