"""The chat adapter, without a model: an `httpx.MockTransport` stands for Ollama."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest

from grounded_docs.domain.usage import Usage
from grounded_docs.llm.adapters import ollama as adapter
from grounded_docs.llm.base import (
    LLMRequest,
    LLMResponse,
    Message,
    ProviderError,
    ToolCall,
    ToolSpec,
)
from tools.record_ollama import AGENT_MODELS, CASES, FIXTURES, record

QUESTION = Message(role="user", content="q")
REQUEST = LLMRequest(messages=(QUESTION,), max_tokens=50)
TOOL = ToolSpec(
    name="look_up",
    description="Looks something up.",
    parameters={
        "type": "object",
        "properties": {
            "options": {
                "type": "object",
                "properties": {"k": {"type": "integer", "minimum": 1, "default": 3}},
            }
        },
        "required": ["options"],
    },
)
Handler = Callable[[httpx.Request], httpx.Response]


def _chat(**changes: Any) -> dict[str, Any]:
    """The body of a good response; a change to None leaves the field out, as Ollama does."""
    body: dict[str, Any] = {
        "model": "m",
        "message": {"role": "assistant", "content": "a"},
        "done": True,
        "done_reason": "stop",
        "total_duration": 1_500_000_000,
        "prompt_eval_count": 11,
        "eval_count": 7,
    }
    return {key: value for key, value in (body | changes).items() if value is not None}


class Server:
    """Keeps the bodies that were sent and plays a script, one item per request."""

    def __init__(self, *script: httpx.Response | type[httpx.TransportError]) -> None:
        self.bodies: list[dict[str, Any]] = []
        self.paths: list[str] = []
        self._script = list(script)

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        self.paths.append(f"{request.method} {request.url.path}")
        item = self._script.pop(0)
        if isinstance(item, httpx.Response):
            return item
        raise item("broken", request=request)


def _provider(handler: Handler, **kwargs: Any) -> adapter.OllamaProvider:
    return adapter.OllamaProvider("m", transport=httpx.MockTransport(handler), **kwargs)


def _generate(response: dict[str, Any], request: LLMRequest = REQUEST) -> LLMResponse:
    return _provider(Server(httpx.Response(200, json=response))).generate(request)


@pytest.fixture
def pauses(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    slept: list[float] = []
    monkeypatch.setattr(adapter, "sleep", slept.append)
    return slept


def test_the_body_of_a_plain_request() -> None:
    server = Server(httpx.Response(200, json=_chat()))

    _provider(server).generate(REQUEST)

    assert server.paths == ["POST /api/chat"]
    assert server.bodies == [
        {
            "model": "m",
            "messages": [{"role": "user", "content": "q"}],
            "stream": False,
            "think": False,
            "truncate": False,
            "options": {
                "temperature": 0,
                "seed": 1,
                "presence_penalty": 0,
                "num_ctx": 8192,
                "num_predict": 50,
            },
        }
    ]


def test_tools_and_tool_messages_are_sent_whole() -> None:
    server = Server(httpx.Response(200, json=_chat()))
    calls = (
        ToolCall(name="look_up", arguments={"options": {"k": 2}}),
        ToolCall(name="look_up", arguments={"options": {"k": 9}}),
    )
    request = LLMRequest(
        messages=(
            Message(role="system", content="s"),
            QUESTION,
            Message(role="assistant", content="", tool_calls=calls),
            Message(role="tool", content="r", tool_name="look_up"),
            Message(role="tool", content="r9", tool_name="look_up"),
        ),
        max_tokens=50,
        tools=(TOOL,),
    )

    _provider(server, context_tokens=4096).generate(request)

    body = server.bodies[0]
    assert body["messages"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": "",
            # A result belongs to its call only by the order.
            "tool_calls": [
                {"function": {"name": "look_up", "arguments": {"options": {"k": 2}}}},
                {"function": {"name": "look_up", "arguments": {"options": {"k": 9}}}},
            ],
        },
        {"role": "tool", "content": "r", "tool_name": "look_up"},
        {"role": "tool", "content": "r9", "tool_name": "look_up"},
    ]
    assert body["tools"] == [
        {
            "type": "function",
            "function": {
                "name": "look_up",
                "description": "Looks something up.",
                "parameters": TOOL.parameters,
            },
        }
    ]
    assert body["options"]["num_ctx"] == 4096
    assert "format" not in body


def test_an_output_schema_is_sent_as_format() -> None:
    server = Server(httpx.Response(200, json=_chat()))
    schema: dict[str, Any] = {"type": "object", "properties": {"n": {"type": "integer"}}}

    _provider(server).generate(LLMRequest(messages=(QUESTION,), max_tokens=5, output_schema=schema))

    assert server.bodies[0]["format"] == schema
    assert "tools" not in server.bodies[0]


def test_a_text_answer() -> None:
    response = _generate(_chat(message={"role": "assistant", "content": "a", "thinking": "t"}))

    assert response == LLMResponse(
        message=Message(role="assistant", content="a"),
        usage=Usage(input_tokens=11, output_tokens=7, latency_ms=1500),
        truncated=False,
    )


def test_tool_calls_without_content() -> None:
    message = {
        "role": "assistant",
        "tool_calls": [
            {"function": {"name": "look_up", "arguments": {"options": {"k": 2}}}},
            {"function": {"name": "other", "arguments": {}}},
        ],
    }

    response = _generate(_chat(message=message))

    assert response.message.content == ""
    assert response.message.tool_calls == (
        ToolCall(name="look_up", arguments={"options": {"k": 2}}),
        ToolCall(name="other", arguments={}),
    )


def test_a_stop_at_max_tokens_is_truncated() -> None:
    assert _generate(_chat(done_reason="length")).truncated


@pytest.mark.parametrize("done_reason", ["load", "unload", "", None, "other"])
def test_another_done_reason_is_not_an_answer(done_reason: str | None) -> None:
    with pytest.raises(ProviderError, match="done_reason"):
        _generate(_chat(done_reason=done_reason))


@pytest.mark.parametrize("field", ["prompt_eval_count", "eval_count", "total_duration"])
@pytest.mark.parametrize("value", [None, 0])
def test_a_missing_count_or_duration_is_an_error(field: str, value: int | None) -> None:
    with pytest.raises(ProviderError, match="no token count or duration"):
        _generate(_chat(**{field: value}))


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>"),
        httpx.Response(200, content=b"\xff"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json=_chat(message=None)),
        httpx.Response(
            200,
            json=_chat(
                message={
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": "t", "arguments": [1]}}],
                }
            ),
        ),
        httpx.Response(
            200,
            json=_chat(
                message={
                    "role": "assistant",
                    "tool_calls": [{"function": {"name": "", "arguments": {}}}],
                }
            ),
        ),
        httpx.Response(200, json=_chat(eval_count=-1)),
    ],
)
def test_an_unusable_body_is_an_error(response: httpx.Response) -> None:
    with pytest.raises(ProviderError, match="unusable response") as caught:
        _provider(Server(response)).generate(REQUEST)
    assert isinstance(caught.value.__cause__, ValueError)


@pytest.mark.parametrize(
    ("item", "message"),
    [
        (httpx.Response(404, json={"error": "model not found"}), "status 404: model not found"),
        (httpx.Response(500, text="broke"), "status 500: broke"),
        (httpx.ReadTimeout, "did not answer in time"),
        (httpx.ConnectTimeout, "did not answer in time"),
        (httpx.Response(500, json=[]), "call to Ollama failed"),
        (httpx.ReadError, "call to Ollama failed.*ReadError"),
        (httpx.RemoteProtocolError, "call to Ollama failed.*RemoteProtocolError"),
    ],
)
def test_a_failed_call_is_an_error_and_is_not_tried_again(
    pauses: list[float], item: httpx.Response | type[httpx.TransportError], message: str
) -> None:
    server = Server(item, httpx.Response(200, json=_chat()))

    with pytest.raises(ProviderError, match=message) as caught:
        _provider(server).generate(REQUEST)

    assert caught.value.__cause__ is not None
    assert (len(server.bodies), pauses) == (1, [])


def test_no_connection_is_tried_three_times(pauses: list[float]) -> None:
    server = Server(*[httpx.ConnectError] * 3)

    with pytest.raises(ProviderError, match="not reachable.*ollama serve") as caught:
        _provider(server).generate(REQUEST)

    assert isinstance(caught.value.__cause__, ConnectionError)
    assert (len(server.bodies), pauses) == (3, [0.5, 1.0])


def test_the_third_attempt_can_succeed(pauses: list[float]) -> None:
    server = Server(httpx.ConnectError, httpx.ConnectError, httpx.Response(200, json=_chat()))

    assert _provider(server).generate(REQUEST).message.content == "a"
    assert (len(server.bodies), pauses) == (3, [0.5, 1.0])


def test_the_call_has_time_limits() -> None:
    limits: list[dict[str, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        limits.append(request.extensions["timeout"])
        return httpx.Response(200, json=_chat())

    _provider(handler).generate(REQUEST)

    assert limits == [{"connect": 5.0, "read": 300.0, "write": 300.0, "pool": 300.0}]


def _replay(path: Path) -> None:
    """Plays a recorded response. Checks the body sent, and that the case ends as it must."""
    fixture = json.loads(path.read_text(encoding="utf-8"))
    received = fixture["response"]
    response = (
        httpx.Response(fixture["status"], text=received)
        if isinstance(received, str)
        else httpx.Response(fixture["status"], json=received)
    )
    server = Server(response)
    case = CASES[path.stem]
    assert fixture["request"] == case.request.model_dump(mode="json"), "record it again"

    case.run(
        adapter.OllamaProvider(
            fixture["model"],
            context_tokens=fixture["context_tokens"],
            transport=httpx.MockTransport(server),
        )
    )

    assert server.bodies == [fixture["body"]]


# The agent models must be recorded; a recording of another model is replayed too.
RECORDED = sorted(
    {model.replace(":", "-") for model in AGENT_MODELS}
    | {path.name for path in FIXTURES.glob("*") if path.is_dir()}
)


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("directory", RECORDED)
def test_recorded_responses(directory: str, case: str) -> None:
    path = FIXTURES / directory / f"{case}.json"
    assert path.is_file(), f"not recorded: {path}; run `uv run python -m tools.record_ollama MODEL`"
    _replay(path)


def test_every_recorded_file_is_a_known_case() -> None:
    assert {path.stem for path in FIXTURES.glob("*/*.json")} <= set(CASES)


def _fake_ollama(request: httpx.Request, **changes: Any) -> httpx.Response:
    """Answers every case of the recorder as it must."""
    body = json.loads(request.content)
    headers = {"x-secret": "not for the file"}
    if body["model"] != "some:model":
        return httpx.Response(404, json={"error": "no such model"}, headers=headers)
    if body["options"]["num_ctx"] == 2048:
        return httpx.Response(400, json={"error": "over the context"}, headers=headers)
    message: dict[str, Any] = {"role": "assistant", "content": '{"evidence":"e","answer":"a"}'}
    if "tools" in body:
        message["tool_calls"] = [{"function": {"name": "look_up_schedule", "arguments": {}}}]
    reason = "length" if body["options"]["num_predict"] < 10 else "stop"
    response = _chat(message=message, done_reason=reason) | changes
    return httpx.Response(200, json=response, headers=headers)


def test_the_recorder_writes_what_the_replay_needs(tmp_path: Path) -> None:
    record("some:model", tmp_path, httpx.MockTransport(_fake_ollama))

    files = sorted((tmp_path / "some-model").iterdir())
    assert [path.stem for path in files] == sorted(CASES)
    for path in files:
        fixture = json.loads(path.read_text(encoding="utf-8"))
        keys = {"model", "context_tokens", "request", "body", "status", "response"}
        assert set(fixture) == keys
        assert "not for the file" not in path.read_text(encoding="utf-8")
        _replay(path)


def _cut_silently(request: httpx.Request) -> httpx.Response:
    small = json.loads(request.content)["options"]["num_ctx"] == 2048
    return httpx.Response(200, json=_chat()) if small else _fake_ollama(request)


def _crash_on_a_long_prompt(request: httpx.Request) -> httpx.Response:
    small = json.loads(request.content)["options"]["num_ctx"] == 2048
    return httpx.Response(500, json={"error": "crash"}) if small else _fake_ollama(request)


def _never_call_a_tool(request: httpx.Request) -> httpx.Response:
    return _fake_ollama(request, message={"role": "assistant", "content": "look_up[ARGS]{}"})


@pytest.mark.parametrize("handler", [_cut_silently, _crash_on_a_long_prompt, _never_call_a_tool])
def test_the_recorder_writes_nothing_if_a_case_goes_wrong(tmp_path: Path, handler: Handler) -> None:
    with pytest.raises((ProviderError, RuntimeError)):
        record("some:model", tmp_path, httpx.MockTransport(handler))
    assert list(tmp_path.iterdir()) == []
