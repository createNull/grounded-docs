import json
from contextlib import nullcontext
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import grounded_docs.api.app as api
from grounded_docs import answering
from grounded_docs.agent.trace import Trace
from grounded_docs.domain.answer import Answer, Citation
from grounded_docs.domain.document import Block, Document, Section
from grounded_docs.llm.base import LLMResponse, ToolCall
from grounded_docs.retrieval.indexing import index_version
from grounded_docs.store import repository as repo
from grounded_docs.store.db import Conn
from tests.fakes import FakeEmbedder, FakeProvider, reply

pytestmark = pytest.mark.integration

QUOTE = "Ferns are watered on Mondays."


@pytest.fixture
def client(conn: Conn, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> TestClient:
    """The endpoint over a stored and indexed version `v1`, without a validator."""
    block = Block(kind="paragraph", text=QUOTE, page=4, hidden_suspect=False)
    section = Section(section_id="ferns", heading_path=("Ferns",), blocks=(block,))
    repo.save_document(conn, Document(version="v1", sections=(section,)), "hash")
    index_version(conn, "v1", FakeEmbedder("fake"))
    monkeypatch.setenv("GDOCS_VALIDATOR", "off")
    monkeypatch.setenv("GDOCS_TRACE_DIR", str(tmp_path))
    monkeypatch.setattr(api, "session", lambda settings: nullcontext(conn))
    monkeypatch.setattr(
        answering, "OllamaEmbedder", lambda model_id, on_tokens: FakeEmbedder("fake", on_tokens)
    )
    return TestClient(api.app)


def _search(version: str) -> LLMResponse:
    return reply("", ToolCall(name="search_docs", arguments={"query": "ferns", "version": version}))


def test_ask_answers_from_the_stored_version_and_leaves_a_trace(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    claim = {"text": "On Mondays.", "citations": [{"section_id": "ferns", "quote": QUOTE}]}
    draft = {"claims": [claim], "status": "answered", "answer_text": "On Mondays."}
    script = [_search("v1"), reply("DONE"), reply(json.dumps(draft))]
    monkeypatch.setattr(answering, "OllamaProvider", lambda model, **_: FakeProvider(script, model))

    response = client.post("/ask", json={"question": "When?", "version": "v1", "model": "fake"})

    assert response.status_code == 200, response.text
    answer = Answer.model_validate_json(response.text)
    assert (answer.status, answer.model_id) == ("answered", "fake")
    citation = Citation(doc_version="v1", page=4, section_id="ferns", quote=QUOTE)
    assert [claim.citations for claim in answer.claims] == [(citation,)]
    trace = Trace.model_validate_json((tmp_path / f"{answer.trace_id}.json").read_text())
    assert trace.answer == answer
    assert QUOTE in trace.messages[3].content  # the result of the search


def test_ask_about_a_version_that_is_not_stored_is_not_found(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    script = [_search("v9")]
    monkeypatch.setattr(answering, "OllamaProvider", lambda model, **_: FakeProvider(script, model))

    response = client.post("/ask", json={"question": "When?", "version": "v9"})

    assert response.status_code == 404
    assert response.json() == {"detail": "version 'v9' cannot be searched: unknown_version"}
