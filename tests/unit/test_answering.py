from pathlib import Path
from typing import cast

import pytest

from grounded_docs import answering
from grounded_docs.agent.tools import ToolResult
from grounded_docs.answering import UnknownPromptError, answerer, ask_settings
from grounded_docs.domain.answer import Answer
from grounded_docs.llm.base import ToolCall
from grounded_docs.store.db import Conn
from tests.fakes import FakeEmbedder, FakeProvider, reply


def test_a_validator_prompt_that_does_not_exist_is_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # away from the developer's `.env`
    monkeypatch.setenv("GDOCS_VALIDATOR", "on")
    monkeypatch.setenv("GDOCS_VALIDATOR_PROMPT", "validator.v999.md")

    with pytest.raises(UnknownPromptError, match="there is no prompt validator.v999.md"):
        answerer(ask_settings("answer-model"))


def test_one_call_of_each_model_may_take_the_whole_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)  # away from the developer's `.env`
    monkeypatch.setenv("GDOCS_VALIDATOR", "on")
    monkeypatch.setenv("GDOCS_VALIDATOR_MODEL", "check-model")
    monkeypatch.setenv("GDOCS_VALIDATOR_PROMPT", "")
    monkeypatch.setenv("GDOCS_MAX_SECONDS", "1234")
    limits: dict[str, float] = {}

    def make_provider(model_id: str, max_seconds: float) -> FakeProvider:
        limits[model_id] = max_seconds
        return FakeProvider([], model_id)

    monkeypatch.setattr(answering, "OllamaProvider", make_provider)
    answerer(ask_settings("answer-model"))

    assert limits == {"answer-model": 1234, "check-model": 1234}


@pytest.fixture
def fake_runtime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Fake models and tools behind `answerer`; the validator is off. Returns the working folder."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)  # away from the developer's `.env`
    monkeypatch.delenv("GDOCS_TRACE_DIR", raising=False)
    monkeypatch.setenv("GDOCS_VALIDATOR", "off")
    monkeypatch.setenv("HOME", str(tmp_path))
    draft = '{"claims": [], "status": "not_in_docs", "answer_text": "Nothing on ferns."}'
    search = ToolCall(name="search_docs", arguments={"query": "ferns", "version": "v1"})

    class FakeTools:
        def __init__(self, conn: object, embedder: object, **kwargs: object) -> None:
            pass

        def run(self, call: ToolCall) -> ToolResult:
            return ToolResult(content="Ferns like shade.")

    def make_provider(model_id: str, max_seconds: float) -> FakeProvider:
        return FakeProvider([reply("", search), reply("DONE"), reply(draft)])

    monkeypatch.setattr(answering, "OllamaProvider", make_provider)
    monkeypatch.setattr(answering, "OllamaEmbedder", lambda *args, **kwargs: FakeEmbedder())
    monkeypatch.setattr(answering, "DocumentTools", FakeTools)
    return work


def ask() -> Answer:
    return answerer(ask_settings("answer-model"))(cast(Conn, None), "Ferns?", "v1")


@pytest.mark.parametrize("folder", ["traces", "~/traces"])
def test_an_answer_leaves_one_trace_file(
    fake_runtime: Path, monkeypatch: pytest.MonkeyPatch, folder: str
) -> None:
    monkeypatch.setenv("GDOCS_TRACE_DIR", folder)

    answer = ask()

    home = fake_runtime.parent
    expected = home / "traces" if folder.startswith("~") else fake_runtime / "traces"
    assert [path.name for path in expected.iterdir()] == [f"{answer.trace_id}.json"]
    assert not (fake_runtime / "~").exists()


def test_without_a_trace_folder_nothing_is_written(fake_runtime: Path) -> None:
    ask()

    assert list(fake_runtime.parent.rglob("*.json")) == []
