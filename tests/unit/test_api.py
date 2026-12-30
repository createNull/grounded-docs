from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import grounded_docs.api.app as api
from grounded_docs.agent.loop import AnswerError, QuestionError, VersionError
from grounded_docs.answering import UnknownPromptError
from grounded_docs.domain.answer import Answer, Citation, Claim, Validation
from grounded_docs.domain.usage import Usage
from grounded_docs.llm.base import ProviderError
from grounded_docs.llm.budget import BudgetExceededError
from grounded_docs.store.db import StoreError


def _usage() -> Usage:
    return Usage(input_tokens=1234, output_tokens=56, latency_ms=28100)


def _not_in_docs() -> Answer:
    return Answer(
        status="not_in_docs",
        answer_text="The docs do not say.",
        claims=(),
        prompt_version="v1",
        model_id="answer-model",
        usage=_usage(),
        trace_id="trace",
    )


def _conflicting() -> Answer:
    ferns = Citation(doc_version="v1", page=3, section_id="ferns", quote="Ferns need water.")
    moss = Citation(doc_version="v1", page=7, section_id="moss", quote="Moss needs shade.")
    return Answer(
        status="conflicting",
        answer_text="The docs disagree.",
        claims=(
            Claim(text="Ferns need water.", citations=(ferns,)),
            Claim(text="Moss needs sun.", citations=(moss,)),
        ),
        conflict=(ferns, moss),
        validation=Validation(model_id="check-model", prompt="validator.v1.md", dropped_claims=1),
        prompt_version="v1",
        model_id="answer-model",
        usage=_usage(),
        trace_id="trace",
    )


class _Connection:
    """Records whether the endpoint closed the connection."""

    def __init__(self) -> None:
        self.closed = False

    def __enter__(self) -> "_Connection":
        return self

    def __exit__(self, *exc: object) -> None:
        self.closed = True


@pytest.fixture
def seen(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Any]:
    """Replaces the database and the answerer; records what the endpoint gives them.
    `seen["answer"]` may be replaced by a test."""
    monkeypatch.chdir(tmp_path)  # away from the developer's `.env`
    monkeypatch.delenv("GDOCS_AGENT_MODEL", raising=False)
    records: dict[str, Any] = {"connection": _Connection(), "answer": lambda *a: _not_in_docs()}

    def connect(settings: object) -> _Connection:
        connection: _Connection = records["connection"]
        return connection

    def make_answerer(settings: Any, on_found: object = None) -> Any:
        records["settings"] = settings

        def answer(conn: object, question: str, version: str) -> Answer:
            records["conn"], records["question"], records["version"] = conn, question, version
            answer: Answer = records["answer"](question, version)
            return answer

        return answer

    monkeypatch.setattr(api, "DatabaseSettings", lambda: None)
    monkeypatch.setattr(api, "session", connect)
    monkeypatch.setattr(api, "answerer", make_answerer)
    return records


@pytest.fixture
def client() -> TestClient:
    return TestClient(api.app)


@pytest.mark.parametrize("make_answer", [_conflicting, _not_in_docs])
def test_ask_returns_the_checked_answer(
    seen: dict[str, Any], client: TestClient, make_answer: Any
) -> None:
    answer = make_answer()
    seen["answer"] = lambda *a: answer

    response = client.post("/ask", json={"question": "Is it?", "version": "v1"})

    assert response.status_code == 200
    assert Answer.model_validate_json(response.text) == answer


def test_ask_gives_the_question_the_version_and_the_connection(
    seen: dict[str, Any], client: TestClient
) -> None:
    client.post("/ask", json={"question": "Is it?", "version": "v7"})

    assert (seen["question"], seen["version"]) == ("Is it?", "v7")
    assert seen["conn"] is seen["connection"]
    assert seen["connection"].closed


def test_the_model_of_the_body_sets_the_settings(seen: dict[str, Any], client: TestClient) -> None:
    client.post("/ask", json={"question": "Is it?", "version": "v1", "model": "body-model"})

    assert seen["settings"].model == "body-model"


def test_without_a_model_the_environment_sets_the_settings(
    seen: dict[str, Any], client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GDOCS_AGENT_MODEL", "env-model")

    client.post("/ask", json={"question": "Is it?", "version": "v1"})

    assert seen["settings"].model == "env-model"


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (QuestionError("the question is empty"), 422),
        (VersionError("version 'v9' cannot be searched"), 404),
        (AnswerError("no usable answer"), 502),
        (BudgetExceededError("token cap of 9 is too low"), 502),
        (ProviderError("Ollama is not reachable"), 502),
        (StoreError("Postgres failed: it is gone"), 503),
    ],
)
def test_a_known_error_is_an_http_error_with_its_message(
    seen: dict[str, Any], client: TestClient, error: Exception, status: int
) -> None:
    def fail(question: str, version: str) -> Answer:
        raise error

    seen["answer"] = fail

    response = client.post("/ask", json={"question": "Is it?", "version": "v1"})

    assert response.status_code == status
    assert response.json() == {"detail": str(error)}
    assert seen["connection"].closed


def test_a_bad_setup_is_an_http_error_with_its_message_and_is_logged(
    seen: dict[str, Any],
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    body = {"question": "Is it?", "version": "v1"}

    def no_prompt(*args: object) -> None:
        raise UnknownPromptError("there is no prompt validator.v9.md")

    def no_database(settings: object) -> None:
        raise StoreError("cannot connect to Postgres")

    monkeypatch.setattr(api, "session", no_database)
    response = client.post("/ask", json=body)
    assert (response.status_code, response.json()["detail"]) == (503, "cannot connect to Postgres")

    monkeypatch.setattr(api, "answerer", no_prompt)
    response = client.post("/ask", json=body)
    assert response.status_code == 500
    assert response.json() == {"detail": "there is no prompt validator.v9.md"}

    monkeypatch.setenv("GDOCS_MAX_TOKENS", "0")
    response = client.post("/ask", json=body)
    assert response.status_code == 500
    assert "GDOCS_MAX_TOKENS: Input should be greater than 0" in response.json()["detail"]
    logged = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert logged[:2] == [
        "cannot connect to Postgres",
        "bad settings: there is no prompt validator.v9.md",
    ]
    assert len(logged) == 3


@pytest.mark.parametrize(
    "body",
    [
        {"question": "Is it?"},
        {"question": "Is it?", "version": "v1", "extra": "field"},
    ],
)
def test_a_bad_body_is_refused_before_any_answer(
    seen: dict[str, Any], client: TestClient, body: dict[str, str]
) -> None:
    response = client.post("/ask", json=body)

    assert response.status_code == 422
    assert "settings" not in seen


# A web page can send both to localhost without a preflight request.
@pytest.mark.parametrize("headers", [{"content-type": "text/plain"}, {}])
def test_a_body_that_is_not_sent_as_json_is_refused_before_any_answer(
    seen: dict[str, Any], client: TestClient, headers: dict[str, str]
) -> None:
    content = '{"question": "Is it?", "version": "v1"}'
    response = client.post("/ask", content=content, headers=headers)

    assert response.status_code == 422
    assert "settings" not in seen


def test_an_unexpected_error_hides_its_message(seen: dict[str, Any]) -> None:
    def fail(question: str, version: str) -> Answer:
        raise RuntimeError("secret")

    seen["answer"] = fail
    client = TestClient(api.app, raise_server_exceptions=False)

    response = client.post("/ask", json={"question": "Is it?", "version": "v1"})

    assert response.status_code == 500
    assert "secret" not in response.text


def test_the_server_responds_while_an_answer_runs(seen: dict[str, Any]) -> None:
    with TestClient(api.app) as client:  # `with`: all requests share one event loop

        def answer(question: str, version: str) -> Answer:
            seen["health"] = client.get("/healthz").status_code
            return _not_in_docs()

        seen["answer"] = answer
        response = client.post("/ask", json={"question": "Is it?", "version": "v1"})

    assert (response.status_code, seen["health"]) == (200, 200)


def test_health_does_not_look_at_the_database(
    monkeypatch: pytest.MonkeyPatch, client: TestClient
) -> None:
    def down(settings: object) -> None:
        raise RuntimeError("the database is down")

    monkeypatch.setattr(api, "session", down)

    response = client.get("/healthz")

    assert (response.status_code, response.json()) == (200, {"status": "ok"})
