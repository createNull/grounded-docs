import json
import re
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from grounded_docs import answering, cli
from grounded_docs.agent.loop import AnswerError, QuestionError, VersionError
from grounded_docs.cli import _answer_text, _shown, app
from grounded_docs.diffing.answers import AnswerDiff
from grounded_docs.domain.answer import Answer, Citation, Claim, Validation
from grounded_docs.domain.document import Block, Chunk, Document, ScoredChunk, Section
from grounded_docs.domain.usage import Usage
from grounded_docs.evals.cases import EvalCase, EvalFact, EvalSet
from grounded_docs.evals.results import read_records
from grounded_docs.llm.base import LLMRequest, Message, ProviderError
from grounded_docs.llm.budget import Budget, BudgetExceededError
from grounded_docs.retrieval.embedder import MODEL_ID
from grounded_docs.store.db import StoreError
from grounded_docs.validate.entailment import Validator
from grounded_docs.validate.evidence import Evidence
from tests.fakes import FakeEmbedder, FakeProvider, reply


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
    ("option", "value"), [("--mode", "other"), ("--chunker", "other"), ("--k", "0"), ("--k", "101")]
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
        ("answer_question", ("ask", "question", "--version", "v1")),
    ],
)
def test_a_provider_error_is_one_line_on_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, call: str, args: tuple[str, ...]
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise ProviderError("Ollama is not reachable")

    monkeypatch.chdir(tmp_path)  # away from the developer's `.env`
    monkeypatch.setattr(cli, "DatabaseSettings", lambda: None)
    monkeypatch.setattr(cli, "session", lambda settings: nullcontext())
    monkeypatch.setattr(answering if call == "answer_question" else cli, call, fail)

    result = CliRunner().invoke(app, args)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # not the error itself, with its traceback
    assert (result.stdout, result.stderr) == ("", "error: Ollama is not reachable\n")


COMMANDS = [
    ("index", "--version", "v1"),
    ("search", "query", "--version", "v1"),
    ("ask", "question", "--version", "v1"),
    ("diff", "--from", "v1", "--to", "v2"),
]


@pytest.mark.parametrize("args", COMMANDS)
def test_a_database_that_fails_is_one_line_on_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: tuple[str, ...]
) -> None:
    def fail(settings: object) -> None:
        raise StoreError("cannot connect to Postgres:\nrefused")

    monkeypatch.chdir(tmp_path)  # away from the developer's `.env`
    monkeypatch.setattr(cli, "DatabaseSettings", lambda: None)
    monkeypatch.setattr(cli, "session", fail)

    result = CliRunner().invoke(app, args)

    assert (result.exit_code, result.stdout) == (1, "")
    assert result.stderr == "error: cannot connect to Postgres: refused\n"


@pytest.mark.parametrize("args", COMMANDS)
def test_a_missing_setting_is_one_line_on_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, args: tuple[str, ...]
) -> None:
    monkeypatch.chdir(tmp_path)  # away from the developer's `.env`
    monkeypatch.setenv("POSTGRES_USER", "u")
    monkeypatch.setenv("POSTGRES_DB", "d")
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)

    result = CliRunner().invoke(app, args)

    assert (result.exit_code, result.stdout) == (1, "")
    assert result.stderr.startswith("error: POSTGRES_PASSWORD: Field required (")
    assert result.stderr.count("\n") == 1


def test_a_pdf_that_cannot_be_ingested_is_one_line_on_stderr(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "DatabaseSettings", lambda: None)
    monkeypatch.setattr(cli, "session", lambda settings: nullcontext())
    monkeypatch.setattr(cli, "load_file_sha256", lambda conn, version: None)
    Path("notes.pdf").write_bytes(b"Only text.")

    result = CliRunner().invoke(app, ["ingest", "notes.pdf", "--version", "v1"])

    assert (result.exit_code, result.stdout) == (1, "")
    assert result.stderr.startswith("error: notes.pdf: not a readable PDF: ")
    assert result.stderr.count("\n") == 1


@pytest.mark.parametrize("version", ["", " ", "\u200b", "v1\u200b", "v\x001"])
def test_ingest_refuses_a_version_that_nobody_could_ask_for(tmp_path: Path, version: str) -> None:
    pdf = tmp_path / "docs.pdf"
    pdf.touch()

    code, output = run("ingest", str(pdf), "--version", version)

    assert code == 2
    assert "it needs a visible name" in output


def test_search_drops_the_characters_that_nobody_can_see(monkeypatch: pytest.MonkeyPatch) -> None:
    queries: list[str] = []

    def search(conn: object, embedder: object, query: str, **kwargs: object) -> list[ScoredChunk]:
        queries.append(query)
        return []

    monkeypatch.setattr(cli, "DatabaseSettings", lambda: None)
    monkeypatch.setattr(cli, "session", lambda settings: nullcontext())
    monkeypatch.setattr(cli, "search", search)

    code, _ = run("search", "fe\udcffrns\u202e", "--version", "v1")

    assert (code, queries) == (0, ["ferns"])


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


def test_shown_drops_a_character_that_would_turn_the_line_around() -> None:
    assert _shown(1, _result("a\u202eb\u200bc")).split("\n", 1)[1] == "   abc"


def _citation(section_id: str, page: int, quote: str) -> Citation:
    return Citation(doc_version="v1", page=page, section_id=section_id, quote=quote)


def _usage() -> Usage:
    return Usage(input_tokens=1234, output_tokens=56, latency_ms=28100)


def _conflicting() -> Answer:
    ferns = Claim(
        text="The first claim text.",
        citations=(
            _citation("garden/ferns", 14, "The quote, first line\nsecond line"),
            _citation("garden/moss", 3, "Another quote"),
        ),
    )
    lamps = Claim(
        text="The second claim text.",
        citations=(_citation("house/lamps", 20, "The third quote"),),
    )
    return Answer(
        status="conflicting",
        answer_text="The first line of the answer.\nThe second line of the answer.",
        claims=(ferns, lamps),
        conflict=(ferns.citations[0], lamps.citations[0]),
        prompt_version="v1",
        model_id="qwen3.5:9b-q4_K_M",
        usage=_usage(),
        trace_id="trace",
    )


def _answered(answer_text: str, claim_text: str, citation: Citation) -> Answer:
    return Answer(
        status="answered",
        answer_text=answer_text,
        claims=(Claim(text=claim_text, citations=(citation,)),),
        prompt_version="v1",
        model_id="qwen3.5:9b-q4_K_M",
        usage=_usage(),
        trace_id="trace",
    )


def _not_in_docs() -> Answer:
    return Answer(
        status="not_in_docs",
        answer_text="The docs do not say.",
        claims=(),
        prompt_version="v1",
        model_id="qwen3.5:9b-q4_K_M",
        usage=_usage(),
        trace_id="trace",
    )


def test_conflicting_answer_layout() -> None:
    assert _answer_text(_conflicting()) == (
        "status: conflicting\n"
        "\n"
        "answer:\n"
        "   | The first line of the answer.\n"
        "   | The second line of the answer.\n"
        "\n"
        "1. The first claim text.\n"
        "   v1, page 14, garden/ferns, one side of the conflict\n"
        "   | The quote, first line\n"
        "   | second line\n"
        "   v1, page 3, garden/moss\n"
        "   | Another quote\n"
        "2. The second claim text.\n"
        "   v1, page 20, house/lamps, one side of the conflict\n"
        "   | The third quote\n"
        "\n"
        "1234 input and 56 output tokens, 28.1 s, qwen3.5:9b-q4_K_M"
    )


def test_answered_layout_has_no_conflict_mark() -> None:
    answer = _answered("A fern grows.", "Ferns grow.", _citation("garden/ferns", 2, "Ferns grow"))
    assert _answer_text(answer) == (
        "status: answered\n"
        "\n"
        "answer:\n"
        "   | A fern grows.\n"
        "\n"
        "1. Ferns grow.\n"
        "   v1, page 2, garden/ferns\n"
        "   | Ferns grow\n"
        "\n"
        "1234 input and 56 output tokens, 28.1 s, qwen3.5:9b-q4_K_M"
    )


def test_not_in_docs_layout_has_no_claims() -> None:
    assert _answer_text(_not_in_docs()) == (
        "status: not_in_docs\n"
        "\n"
        "answer:\n"
        "   | The docs do not say.\n"
        "\n"
        "1234 input and 56 output tokens, 28.1 s, qwen3.5:9b-q4_K_M"
    )


def test_text_of_the_model_and_the_documents_cannot_pass_for_our_lines() -> None:
    unseen = "\x1b\u202e\r"
    fake = "\n\n1. Fake\n   v1, page 3, garden/moss\n   | Fake"
    answer = _answered(
        f"Yes.{unseen}\nstatus: conflicting{fake}",
        f"Claim{unseen}{fake}",
        _citation("garden/ferns", 1, f"Quote{unseen}[31m{fake}\u2028next"),
    )
    output = _answer_text(answer)
    assert not any(character in output for character in unseen)
    ours = [line for line in output.splitlines() if not line.startswith("   | ")]
    assert ours == [
        "status: answered",
        "",
        "answer:",
        "",
        "1. Claim 1. Fake v1, page 3, garden/moss | Fake",
        "   v1, page 1, garden/ferns",
        "",
        "1234 input and 56 output tokens, 28.1 s, qwen3.5:9b-q4_K_M",
    ]


@pytest.mark.parametrize(
    ("dropped", "line"),
    [
        (0, ""),
        (1, "1 claim was dropped, because it could not be confirmed.\n\n"),
        (2, "2 claims were dropped, because they could not be confirmed.\n\n"),
    ],
)
def test_the_layout_says_how_many_claims_were_dropped(dropped: int, line: str) -> None:
    validation = Validation(model_id="small", prompt="validator.v1.md", dropped_claims=dropped)
    answered = _answered("A.", "Ferns grow.", _citation("garden/ferns", 2, "Ferns grow."))
    cost = "1234 input and 56 output tokens, 28.1 s, qwen3.5:9b-q4_K_M"

    assert _answer_text(answered.model_copy(update={"validation": validation})) == (
        "status: answered\n\nanswer:\n   | A.\n\n1. Ferns grow.\n"
        f"   v1, page 2, garden/ferns\n   | Ferns grow.\n\n{line}{cost}"
    )
    none_left = _not_in_docs().model_copy(update={"validation": validation})
    assert _answer_text(none_left) == (
        f"status: not_in_docs\n\nanswer:\n   | The docs do not say.\n\n{line}{cost}"
    )


def _words(output: str) -> str:
    plain = re.sub(r"\x1b\[[0-9;]*m", "", output).replace("\u2502", " ")
    return " ".join(plain.split())


@pytest.fixture
def ask_wiring(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Replaces the model, the embedder, the tools and the answer; records what the command
    gives them. `seen["answer"]` may be replaced by a test."""
    monkeypatch.chdir(tmp_path)
    switches = ("AGENT_MODEL", "CHUNKER", "RETRIEVAL", "MAX_TOKENS", "MAX_SECONDS")
    for name in (*switches, "VALIDATOR", "VALIDATOR_MODEL", "VALIDATOR_PROMPT", "TRACE_DIR"):
        monkeypatch.delenv(f"GDOCS_{name}", raising=False)
    seen: dict[str, Any] = {}

    class RecordingBudget(Budget):
        def __init__(self, max_tokens: int, max_seconds: float) -> None:
            seen["caps"] = (max_tokens, max_seconds)
            seen["budget"] = self
            seen.setdefault("budgets", []).append(self)
            super().__init__(max_tokens, max_seconds)

    class FakeTools:
        def __init__(self, conn: object, embedder: FakeEmbedder, **kwargs: object) -> None:
            seen["tools"] = kwargs
            self.embedder = embedder

    def make_provider(model_id: str, max_seconds: float) -> FakeProvider:
        seen.setdefault("model", model_id)  # the agent model is made first
        seen.setdefault("models", []).append(model_id)
        return FakeProvider([reply("ok")], model_id=model_id)

    def make_embedder(
        model_id: str, on_tokens: Callable[[int], None] | None = None
    ) -> FakeEmbedder:
        seen["embedding model"] = model_id
        return FakeEmbedder(model_id, on_tokens)

    def answer(
        question: str, version: str, *, provider: Any, documents: Any, validator: Any, **_: Any
    ) -> Answer:
        seen["question"], seen["version"] = question, version
        seen["validator"] = validator
        documents.embedder.embed(["one two three"])  # three tokens of the embedder
        request = LLMRequest(messages=(Message(role="user", content=question),), max_tokens=10)
        provider.generate(request)
        return _not_in_docs()

    seen["answer"] = answer
    monkeypatch.setattr(cli, "DatabaseSettings", lambda: None)
    monkeypatch.setattr(cli, "session", lambda settings: nullcontext())
    monkeypatch.setattr(answering, "OllamaProvider", make_provider)
    monkeypatch.setattr(cli, "OllamaEmbedder", make_embedder)
    monkeypatch.setattr(answering, "OllamaEmbedder", make_embedder)
    monkeypatch.setattr(answering, "DocumentTools", FakeTools)
    monkeypatch.setattr(answering, "Budget", RecordingBudget)
    monkeypatch.setattr(answering, "answer_question", lambda *a, **k: seen["answer"](*a, **k))
    return seen


def test_ask_without_a_version_is_a_usage_error() -> None:
    code, output = run("ask", "question")
    assert code == 2
    assert "Missing option '--version'" in output


def test_ask_gives_the_question_the_version_and_the_settings(
    ask_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_CHUNKER", "section")
    monkeypatch.setenv("GDOCS_RETRIEVAL", "vector")
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v7", "--model", "flag-model"])

    assert result.exit_code == 0, result.output
    assert ask_wiring["model"] == "flag-model"
    assert ask_wiring["question"] == "Is it?"
    assert ask_wiring["version"] == "v7"
    assert ask_wiring["embedding model"] == MODEL_ID
    assert ask_wiring["tools"] == {"strategy": "section", "mode": "vector", "on_found": None}
    assert ask_wiring["caps"] == (100_000, 300)


def test_ask_without_the_model_option_uses_the_environment(
    ask_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_AGENT_MODEL", "env-model")
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert result.exit_code == 0, result.output
    assert ask_wiring["model"] == "env-model"


def test_ask_caps_come_from_the_environment(
    ask_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_MAX_TOKENS", "500")
    monkeypatch.setenv("GDOCS_MAX_SECONDS", "90")
    ask_wiring["answer"] = lambda *args, **kwargs: _not_in_docs()
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert result.exit_code == 0, result.output
    assert ask_wiring["caps"] == (500, 90)


def test_the_validator_is_off_by_the_environment(
    ask_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_VALIDATOR", "off")

    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert result.exit_code == 0, result.output
    assert ask_wiring["validator"] is None
    assert ask_wiring["models"] == ["qwen3.5:9b-q4_K_M"]


def test_a_validator_prompt_that_does_not_exist(
    ask_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_VALIDATOR_PROMPT", "validator.v999.md")

    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert result.exit_code == 1
    assert result.output == "error: there is no prompt validator.v999.md\n"


def test_the_validator_gets_its_model_its_prompt_and_the_budget_of_the_run(
    ask_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_VALIDATOR_MODEL", "small-model")
    monkeypatch.setenv("GDOCS_VALIDATOR_PROMPT", "validator.v7.md")
    monkeypatch.setenv("GDOCS_MAX_TOKENS", "3000")
    loaded: list[str] = []

    def load(name: str) -> str:
        loaded.append(name)
        return "prompt"

    monkeypatch.setattr(answering, "load_validator_prompt", load)

    def answer(*args: object, validator: Validator, **kwargs: object) -> Answer:
        assert (validator.model_id, validator.prompt_name) == ("small-model", "validator.v7.md")
        assert loaded == ["validator.v7.md"]
        evidence = Evidence(heading_path=("Garden",), header=None, text="Ferns grow.")
        validator.judge("Ferns grow.", [evidence])  # 15 tokens of the shared budget
        ask_wiring["budget"].check(3000 - 15)
        with pytest.raises(BudgetExceededError, match="15 used"):
            ask_wiring["budget"].check(3000 - 14)
        return _not_in_docs()

    ask_wiring["answer"] = answer
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert result.exit_code == 0, result.output
    assert ask_wiring["models"] == ["qwen3.5:9b-q4_K_M", "small-model"]


def test_tokens_of_the_embedder_count_in_the_token_cap(
    ask_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_MAX_TOKENS", "5")
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert (result.exit_code, result.stdout) == (1, "")
    assert result.stderr.startswith("error: token cap of 5 is too low: 3 used")


def test_ask_prints_the_answer(ask_wiring: dict[str, Any]) -> None:
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert result.exit_code == 0, result.output
    assert result.stdout == (
        "status: not_in_docs\n\nanswer:\n   | The docs do not say.\n\n"
        "1234 input and 56 output tokens, 28.1 s, qwen3.5:9b-q4_K_M\n"
    )


@pytest.mark.parametrize(
    ("error", "shown"),
    [
        (AnswerError("no usable answer"), "no usable answer"),
        (BudgetExceededError("token cap of 9 is too low"), "token cap of 9 is too low"),
        (
            ProviderError("bad reply: \x1b[31mx\nstatus: answered"),
            "bad reply: [31mx status: answered",
        ),
    ],
)
def test_a_failed_answer_is_one_line_on_stderr(
    ask_wiring: dict[str, Any], error: Exception, shown: str
) -> None:
    def fail(*args: object, **kwargs: object) -> Answer:
        raise error

    ask_wiring["answer"] = fail
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # not the error itself, with its traceback
    assert (result.stdout, result.stderr) == ("", f"error: {shown}\n")


def test_a_bad_question_is_a_usage_error_about_the_question(
    ask_wiring: dict[str, Any],
) -> None:
    def refuse(*args: object, **kwargs: object) -> Answer:
        raise QuestionError("a question needs 1 to 1000 characters")

    ask_wiring["answer"] = refuse
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert result.exit_code == 2
    expected = "Invalid value for question: a question needs 1 to 1000 characters"
    assert expected in _words(result.output)


def test_an_unusable_version_is_a_usage_error_about_the_version(
    ask_wiring: dict[str, Any],
) -> None:
    def refuse(*args: object, **kwargs: object) -> Answer:
        raise VersionError("version 'v9' cannot be searched: unknown_version")

    ask_wiring["answer"] = refuse
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v9"])

    words = _words(result.output)
    assert result.exit_code == 2
    assert "--version" in words
    assert "unknown_version" in words
    assert "gdocs ingest" in words


def test_an_unexpected_value_error_is_not_a_usage_error(ask_wiring: dict[str, Any]) -> None:
    def broken(*args: object, **kwargs: object) -> Answer:
        raise ValueError("a bug")

    ask_wiring["answer"] = broken
    result = CliRunner().invoke(app, ["ask", "Is it?", "--version", "v1"])

    assert result.exit_code == 1
    assert isinstance(result.exception, ValueError)


def _version(version: str, **texts: str) -> Document:
    sections = tuple(
        Section(
            section_id=name,
            heading_path=(name,),
            blocks=(Block(kind="paragraph", text=text, page=4, hidden_suspect=False),),
        )
        for name, text in texts.items()
    )
    return Document(version=version, sections=sections)


STORED = {
    "v1": _version("v1", ferns="Ferns need 1 cup.", moss="Moss is soft.", lamps="Old lamps."),
    "v2": _version("v2", ferns="Ferns need 2 cups.", moss="Moss is soft.", rugs="Red rugs."),
}
CHANGED = "v1 to v2: 3 of 4 sections differ\n\nchanged  ferns\nremoved  lamps\nadded    rugs\n"


def _cited(version: str, section_id: str) -> Answer:
    quote = next(s for s in STORED[version].sections if s.section_id == section_id).text
    citation = Citation(doc_version=version, page=4, section_id=section_id, quote=quote)
    return _answered(f"It is {version}.", "Claim.", citation)


@pytest.fixture
def diff_wiring(ask_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """`ask_wiring` with two stored versions; the question says which answers it gets."""

    class FakeConn:
        def commit(self) -> None:
            ask_wiring["committed"] = True

    def answer(question: str, version: str, **kwargs: object) -> Answer:
        assert ask_wiring["committed"]
        ask_wiring.setdefault("asked", []).append((question, version))
        if question in ("About moss?", "About\nmoss?"):
            return _cited(version, "moss")
        if question == "Stored again?":
            other = Citation(doc_version=version, page=4, section_id="moss", quote="Not there.")
            return _answered("It is.", "Claim.", other)
        if question == "No index?":
            raise VersionError("version 'v1' cannot be searched")
        if question == "Unstable?":
            return _cited(version, "moss") if version == "v1" else _not_in_docs()
        if question == "Fails?" and version == "v2":
            raise AnswerError("no\nanswer")
        if question == "Down?":
            ask_wiring["written"] = Path("out.jsonl").read_text(encoding="utf-8")
            raise ProviderError("Ollama is not reachable")
        return _cited(version, "ferns")

    ask_wiring["answer"] = answer
    monkeypatch.setattr(cli, "session", lambda settings: nullcontext(FakeConn()))
    monkeypatch.setattr(cli, "load_document", lambda conn, version: STORED.get(version))
    return ask_wiring


def _file(*questions: tuple[str, str, list[str]]) -> str:
    entries = [{"id": i, "question": q, "sections": s} for i, q, s in questions]
    Path("questions.json").write_text(json.dumps(entries), encoding="utf-8")
    return "questions.json"


def _diff(*args: str) -> Any:
    return CliRunner().invoke(app, ["diff", "--from", "v1", "--to", "v2", *args])


def test_diff_without_questions_uses_no_model(
    diff_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("no model may be made")

    monkeypatch.setattr(answering, "OllamaProvider", refuse)
    monkeypatch.setattr(cli, "OllamaEmbedder", refuse)
    monkeypatch.setattr(answering, "OllamaEmbedder", refuse)

    result = _diff()

    assert (result.exit_code, result.stdout) == (0, CHANGED)


def test_diff_of_equal_versions_prints_one_line(
    diff_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    same = {v: STORED["v1"].model_copy(update={"version": v}) for v in STORED}
    monkeypatch.setattr(cli, "load_document", lambda conn, version: same[version])

    assert _diff().stdout == "v1 to v2: 0 of 3 sections differ\n"


def test_diff_prints_each_result_and_the_totals(diff_wiring: dict[str, Any]) -> None:
    questions = _file(
        ("Q-1", "About ferns?", ["ferns"]),
        ("Q-2", "Fails?", ["ferns"]),
        ("Q-3", "About\nmoss?", []),
        ("Q-4", "Unstable?", []),
    )

    result = _diff("--questions", questions, "--out", "out.jsonl")

    assert result.exit_code == 0, result.output
    assert result.stdout.startswith(CHANGED + "\nquestions: 2 about these sections, and 2")
    assert result.stdout.split("of the 2 others as a control\n", 1)[1] == (
        "\nQ-1 changed: About ferns?\n\n"
        "v1: answered\n   | It is v1.\n1. Claim.\n"
        "   v1, page 4, ferns, not the same in v2\n   | Ferns need 1 cup.\n\n"
        "v2: answered\n   | It is v2.\n1. Claim.\n"
        "   v2, page 4, ferns, not the same in v1\n   | Ferns need 2 cups.\n"
        "\nQ-2 failed: Fails?\n   v2: no answer\n"
        "\nQ-3 unchanged: About moss?\n"
        "\nQ-4 unstable: Unstable?\n\n"
        "v1: answered\n   | It is v1.\n1. Claim.\n"
        "   v1, page 4, moss\n   | Moss is soft.\n\n"
        "v2: not_in_docs\n   | The docs do not say.\n"
        "\nchanged 1, unchanged 1, unstable 1, failed 1\n"
        "control questions: changed 0 of 2\n"
        f"{result.stdout.splitlines()[-1]}\n"
    )
    # Of the seven answers that exist.
    assert result.stdout.splitlines()[-1] == (
        "8638 input and 392 output tokens, 196.7 s, qwen3.5:9b-q4_K_M"
    )
    lines = Path("out.jsonl").read_text(encoding="utf-8").splitlines()
    written = [AnswerDiff.model_validate_json(line) for line in lines]
    assert [r.outcome for r in written] == ["changed", "failed", "unchanged", "unstable"]
    assert len({id(budget) for budget in diff_wiring["budgets"]}) == 8


def test_diff_writes_each_result_before_the_next_question(diff_wiring: dict[str, Any]) -> None:
    questions = _file(("Q-1", "About ferns?", ["ferns"]), ("Q-2", "Down?", ["ferns"]))

    result = _diff("--questions", questions, "--out", "out.jsonl")

    assert result.exit_code == 1
    assert result.stderr == "error: Ollama is not reachable\n"
    assert "Q-1 changed" in result.stdout
    assert len(diff_wiring["written"].splitlines()) == 1
    assert Path("out.jsonl").read_text(encoding="utf-8") == diff_wiring["written"]


def test_diff_ends_if_the_documentation_changed_during_the_run(
    diff_wiring: dict[str, Any],
) -> None:
    result = _diff("--questions", _file(("Q-1", "Stored again?", [])))

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert "the stored documentation changed during the run" in result.stderr


def test_diff_of_a_version_without_an_index_is_a_usage_error(diff_wiring: dict[str, Any]) -> None:
    result = _diff("--questions", _file(("Q-1", "No index?", [])), "--out", "out.jsonl")

    assert result.exit_code == 2
    assert not Path("out.jsonl").exists()  # an empty file would stop the next run
    assert "cannot be searched; run `gdocs ingest` and `gdocs index` first" in _words(result.output)


def test_diff_takes_the_model_and_the_control_count(diff_wiring: dict[str, Any]) -> None:
    questions = _file(("Q-1", "About moss?", []), ("Q-2", "Unstable?", []))

    result = _diff("--questions", questions, "--control", "1", "--model", "flag-model")

    assert result.exit_code == 0, result.output
    assert "questions: 0 about these sections, and 1 of the 2 others as a control" in result.stdout
    assert diff_wiring["model"] == "flag-model"
    assert result.stdout.splitlines()[-1].endswith(", flag-model")


@pytest.mark.parametrize("option", ["--from", "--to"])
def test_diff_of_a_version_that_is_not_stored(diff_wiring: dict[str, Any], option: str) -> None:
    args = {"--from": "v1", "--to": "v2"} | {option: "v9"}
    code, output = run("diff", *(part for pair in args.items() for part in pair))

    assert code == 2
    assert option in output
    assert "'v9' is not stored; run `gdocs ingest`" in _words(output)


@pytest.mark.parametrize(
    ("text", "said"),
    [("not json", "Invalid JSON"), (None, "names section nowhere")],
)
def test_diff_with_a_bad_questions_file(
    diff_wiring: dict[str, Any], text: str | None, said: str
) -> None:
    questions = _file(("Q-1", "About?", ["nowhere"]))
    if text is not None:
        Path(questions).write_text(text, encoding="utf-8")

    result = _diff("--questions", questions, "--out", "out.jsonl")

    assert result.exit_code == 2
    assert isinstance(result.exception, SystemExit)
    assert "--questions" in _words(result.output)
    assert said in _words(result.output)
    assert not Path("out.jsonl").exists()


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("--out", "out.jsonl"), "it needs --questions"),
        (("--control", "-1"), "--control"),
        (("--questions", "missing.json"), "does not exist"),
    ],
)
def test_diff_usage_errors(diff_wiring: dict[str, Any], args: tuple[str, ...], said: str) -> None:
    result = _diff(*args)

    assert result.exit_code == 2
    assert said in _words(result.output)


@pytest.mark.parametrize("path", ["no/such/out.jsonl", "questions.json"])
def test_diff_with_an_out_path_that_cannot_be_a_new_file(
    diff_wiring: dict[str, Any], path: str
) -> None:
    result = _diff("--questions", _file(), "--out", path)

    assert result.exit_code == 2
    assert "--out" in _words(result.output)
    assert "asked" not in diff_wiring
    assert Path("questions.json").read_text(encoding="utf-8") == "[]"


def _eval_case(number: int, split: str = "dev") -> EvalCase:
    return EvalCase(
        question_id=f"Q-90{number}",
        version="v1",
        question=f"Ferns {number}?",
        type="single_hop",
        split=split,  # type: ignore[arg-type]
        suites=("full", "smoke"),
        expected_status="answered",
        gold_fact_ids=("F-901",),
    )


EVAL_SET = EvalSet(
    facts=(
        EvalFact(
            id="F-901",
            version="v1",
            section_id="ferns",
            passage="Ferns need 1 cup.",
            value="1",
            unit=None,
        ),
    ),
    canaries=(),
    cases=(_eval_case(1), _eval_case(2), _eval_case(3), _eval_case(4, "holdout")),
)


@pytest.fixture
def eval_wiring(diff_wiring: dict[str, Any]) -> dict[str, Any]:
    """`diff_wiring` with a cases file; each question gets the cited answer about the ferns."""
    Path("cases.json").write_text(EVAL_SET.model_dump_json(), encoding="utf-8")
    diff_wiring["answer"] = lambda question, version, **kwargs: _cited(version, "ferns")
    return diff_wiring


def _eval(*args: str) -> Any:
    return CliRunner().invoke(app, ["eval", "cases.json", *args])


def test_eval_writes_and_prints_each_record(eval_wiring: dict[str, Any]) -> None:
    result = _eval("--out", "out.jsonl", "--commit", "abc123", "--variant", "mine")

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert lines[0] == "1 holdout cases are left out"
    assert re.fullmatch(r"Q-901/v1 trial 0: answer_correct, retrieved.*, 0\.0 s", lines[1])
    assert lines[-1] == "3 records: 0 ok, 3 with something wrong, 0 failed"
    records = read_records(Path("out.jsonl").read_text(encoding="utf-8"))
    assert [r.case_id for r in records] == ["Q-901/v1", "Q-902/v1", "Q-903/v1"]
    assert records[0].run_id == records[2].run_id
    assert records[0].run_id.startswith("smoke-")
    assert "-abc123-" in records[0].run_id
    assert (records[0].git_sha, records[0].variant) == ("abc123", "mine")
    assert records[0].tags["model"] == "qwen3.5:9b-q4_K_M"
    assert records[0].tags["validator"].startswith("qwen3.5:")
    assert records[0].tags["validator"].endswith(".md)")
    assert records[0].tags["chunker"] == "fixed"
    assert len({id(budget) for budget in eval_wiring["budgets"]}) == 3


def test_eval_gives_the_searches_to_the_metrics(
    eval_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_VALIDATOR", "off")
    found = _result("Ferns need 1 cup.").chunk.model_copy(update={"section_id": "ferns"})

    def answer(question: str, version: str, **kwargs: object) -> Answer:
        eval_wiring["tools"]["on_found"]([found])
        return _cited(version, "ferns")

    eval_wiring["answer"] = answer
    result = _eval("--out", "out.jsonl", "--holdout", "--model", "flag-model", "--trials", "2")

    assert result.exit_code == 0, result.output
    assert "left out" not in result.stdout
    records = read_records(Path("out.jsonl").read_text(encoding="utf-8"))
    assert len(records) == 8
    assert all(r.metrics["retrieved_gold_at_5"] for r in records)
    assert records[0].tags["model"] == eval_wiring["model"] == "flag-model"
    assert records[0].tags["validator"] == "off"
    assert records[0].git_sha is None


def test_eval_reads_its_settings_once(
    eval_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    models: list[str] = []

    def answer(question: str, version: str, **kwargs: object) -> Answer:
        models.append(eval_wiring["model"])
        monkeypatch.setenv("GDOCS_AGENT_MODEL", "changed-model")
        return _cited(version, "ferns")

    eval_wiring["answer"] = answer
    assert _eval("--out", "out.jsonl").exit_code == 0

    records = read_records(Path("out.jsonl").read_text(encoding="utf-8"))
    assert models == [record.tags["model"] for record in records]


def test_eval_stops_when_the_model_runtime_is_down(eval_wiring: dict[str, Any]) -> None:
    def down(*args: object, **kwargs: object) -> Answer:
        raise ProviderError("Ollama is not reachable")

    eval_wiring["answer"] = down
    result = _eval("--out", "out.jsonl", "--trials", "3")

    assert result.exit_code == 1
    assert result.stderr == "error: Ollama is not reachable\n"
    assert len(read_records(Path("out.jsonl").read_text(encoding="utf-8"))) == 3


def test_eval_leaves_no_empty_file(eval_wiring: dict[str, Any]) -> None:
    def refuse(*args: object, **kwargs: object) -> Answer:
        raise VersionError("version 'v1' cannot be searched")

    eval_wiring["answer"] = refuse
    result = _eval("--out", "out.jsonl")

    assert result.exit_code == 2
    assert "gdocs index" in _words(result.output)
    assert not Path("out.jsonl").exists()


@pytest.mark.parametrize(
    ("args", "said"),
    [
        ((), "it is needed to run"),
        (("--out", "out.jsonl", "--suite", "other"), "the suites are: full, smoke"),
        (("--out", "out.jsonl", "--trials", "0"), "--trials"),
        (("--out", "out.jsonl", "--variant", " "), "--variant"),
        (("--out", "cases.json"), "--out"),
    ],
)
def test_eval_usage_errors(eval_wiring: dict[str, Any], args: tuple[str, ...], said: str) -> None:
    result = _eval(*args)

    assert result.exit_code == 2
    assert said in _words(result.output)
    assert "asked" not in eval_wiring


def test_eval_of_a_bad_cases_file(eval_wiring: dict[str, Any]) -> None:
    Path("cases.json").write_text("{}", encoding="utf-8")

    result = _eval("--out", "out.jsonl")

    assert result.exit_code == 2
    assert "CASES" in _words(result.output)


@pytest.mark.parametrize(
    "stored",
    [
        _version("v1", ferns="Ferns need 11 cup."),
        _version("v1", moss="Ferns need 1 cup."),
    ],
)
def test_eval_refuses_a_stored_version_that_the_cases_are_not_about(
    eval_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch, stored: Document
) -> None:
    monkeypatch.setattr(cli, "load_document", lambda conn, version: stored)

    result = _eval("--out", "out.jsonl")

    assert result.exit_code == 1
    assert "F-901 is not in section ferns; run `gdocs ingest` and `gdocs index`" in result.stderr
    assert not Path("out.jsonl").exists()
    assert "budgets" not in eval_wiring


def test_eval_estimate_needs_no_database(
    eval_wiring: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _eval("--out", "out.jsonl").exit_code == 0
    text = Path("out.jsonl").read_text(encoding="utf-8")
    Path("times.jsonl").write_text(
        re.sub(r'"latency_ms":\d+', '"latency_ms":1200000', text), encoding="utf-8"
    )

    def refuse(*args: object) -> None:
        raise AssertionError("no database")

    monkeypatch.setattr(cli, "session", refuse)
    result = _eval("--estimate-from", "times.jsonl", "--trials", "2")

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[1] == "3 cases, 2 trials: about 2 h 0 min (7200 s)"
    assert "times from qwen3.5:9b-q4_K_M, validator qwen3.5:" in result.stdout


def test_eval_report_writes_next_to_one_file(eval_wiring: dict[str, Any]) -> None:
    assert _eval("--out", "out.jsonl").exit_code == 0

    result = CliRunner().invoke(app, ["eval-report", "out.jsonl"])

    assert result.exit_code == 0, result.output
    assert result.stdout == "wrote out.md\n"
    assert Path("out.md").read_text(encoding="utf-8").startswith("# Eval report\n")


def test_eval_report_of_several_files(eval_wiring: dict[str, Any]) -> None:
    for name, variant in (("a.jsonl", "one"), ("b.jsonl", "two")):
        assert _eval("--out", name, "--variant", variant).exit_code == 0

    result = CliRunner().invoke(app, ["eval-report", "a.jsonl", "b.jsonl", "--out", "all.md"])

    assert result.exit_code == 0, result.output
    text = Path("all.md").read_text(encoding="utf-8")
    assert "qwen3.5:9b-q4_K_M, one" in text
    assert "qwen3.5:9b-q4_K_M, two" in text


@pytest.mark.parametrize(
    ("args", "said"),
    [
        (("a.jsonl", "a.jsonl"), "several results files need it"),
        (("a.jsonl", "--out", "a.jsonl"), "overwrite results"),
        (("a.jsonl", "--out", "other.jsonl"), "overwrite results"),
        (("a.jsonl", "--out", "missing/a.md"), "No such file"),
        (("a.jsonl", "a.jsonl", "--out", "r.md"), "two records"),
        (("empty.jsonl",), "no records"),
        (("bad.jsonl",), "bad.jsonl"),
    ],
)
def test_eval_report_usage_errors(
    eval_wiring: dict[str, Any], args: tuple[str, ...], said: str
) -> None:
    assert _eval("--out", "a.jsonl").exit_code == 0
    before = Path("a.jsonl").read_text(encoding="utf-8")
    Path("bad.jsonl").write_text("{}\n", encoding="utf-8")
    Path("empty.jsonl").write_text("", encoding="utf-8")

    result = CliRunner().invoke(app, ["eval-report", *args])

    assert result.exit_code == 2
    assert said in _words(result.output)
    assert Path("a.jsonl").read_text(encoding="utf-8") == before
