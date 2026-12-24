"""Records real responses of a local model, for the offline tests of the adapter.

Usage: uv run python -m tools.record_ollama MODEL

Writes tests/fixtures/ollama/<model>/<case>.json, all cases or none. Needs Ollama with MODEL pulled.
No HTTP header is written, as one can hold a key.
"""

import json
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import jsonschema

from grounded_docs.llm.adapters.ollama import CONTEXT_TOKENS, OllamaProvider
from grounded_docs.llm.base import (
    LLMRequest,
    LLMResponse,
    Message,
    ProviderError,
    ToolCall,
    ToolSpec,
)

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures" / "ollama"
AGENT_MODELS = ("qwen3.5:9b-q4_K_M", "ministral-3:14b-instruct-2512-q4_K_M")  # ADR-0004
UNKNOWN_MODEL = "grounded-docs-no-such-model:latest"
SMALL_CONTEXT = 2048  # Ollama uses no smaller one, whatever the request says
TOO_LONG = "status 400.*context"  # the error for a prompt over the context

SYSTEM = Message(role="system", content="You help the staff of an office. Be brief.")
QUESTION = Message(role="user", content="When is the coffee machine in the kitchen descaled?")
TWO_QUESTIONS = Message(
    role="user", content="When is the coffee machine descaled, and when is the fridge cleaned?"
)
# With `minimum`, `default` and nested `properties`, which `Client.chat` would drop.
SCHEDULE_TOOL = ToolSpec(
    name="look_up_schedule",
    description="Looks up the cleaning schedule of the office kitchen.",
    parameters={
        "type": "object",
        "properties": {
            "item": {"type": "string", "description": "What is cleaned."},
            "options": {
                "type": "object",
                "properties": {"max_entries": {"type": "integer", "minimum": 1, "default": 3}},
            },
        },
        "required": ["item"],
    },
)
ANSWER_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"evidence": {"type": "string"}, "answer": {"type": "string"}},
    "required": ["evidence", "answer"],
    "additionalProperties": False,
}
TWO_ANSWERS_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"coffee_machine": {"type": "string"}, "fridge": {"type": "string"}},
    "required": ["coffee_machine", "fridge"],
    "additionalProperties": False,
}


def _log(lines: int) -> str:
    return "".join(
        f"Line {n}: the log rotation job finished without errors. " for n in range(lines)
    )


def long_conversation() -> tuple[Message, ...]:
    """Several long messages, together far over `SMALL_CONTEXT` tokens."""
    log = _log(70)
    turns = tuple(
        message
        for part in ("first", "second", "third")
        for message in (
            Message(role="user", content=f"Here is the {part} log file. {log}"),
            Message(role="assistant", content=f"I have read the {part} log file."),
        )
    )
    return (SYSTEM, *turns, Message(role="user", content="Did any job fail?"))


def _lookups(*items: str) -> Message:
    """An assistant message that looks up each of `items`."""
    calls = tuple(ToolCall(name=SCHEDULE_TOOL.name, arguments={"item": item}) for item in items)
    return Message(role="assistant", content="", tool_calls=calls)


def _result(content: str) -> Message:
    return Message(role="tool", content=content, tool_name=SCHEDULE_TOOL.name)


def _calls(*items: str) -> Callable[[LLMResponse], bool]:
    """One call for each of `items`, in this order."""

    def good(response: LLMResponse) -> bool:
        calls = response.message.tool_calls
        return len(calls) == len(items) and all(
            call.name == SCHEDULE_TOOL.name and item in str(call.arguments.get("item")).lower()
            for call, item in zip(calls, items, strict=True)
        )

    return good


def _answers(schema: dict[str, Any], **days: str) -> Callable[[LLMResponse], bool]:
    """JSON that fits `schema` (raises if not), and each field in `days` names only its day."""

    def good(response: LLMResponse) -> bool:
        answer = json.loads(response.message.content)
        jsonschema.validate(answer, schema)
        return all(
            [day for day in ("friday", "monday") if day in answer[field].lower()] == [expected]
            for field, expected in days.items()
        )

    return good


@dataclass(frozen=True)
class Case:
    request: LLMRequest
    context_tokens: int = CONTEXT_TOKENS
    model: str | None = None  # None for the model that is recorded
    good: Callable[[LLMResponse], bool] | None = None
    error: str | None = None  # instead of `good`: a pattern of the ProviderError it must end in

    def run(self, provider: OllamaProvider) -> None:
        """Raises if the case does not end as it must."""
        try:
            response = provider.generate(self.request)
        except ProviderError as error:
            if self.error is None or not re.search(self.error, str(error)):
                raise
        else:
            if self.good is None or not self.good(response):
                raise RuntimeError(f"not the expected response: {response}")


CASES = {
    "answer": Case(
        LLMRequest(messages=(SYSTEM, QUESTION), max_tokens=300),
        good=lambda r: bool(r.message.content) and not r.message.tool_calls and not r.truncated,
    ),
    "tool_call": Case(
        LLMRequest(
            messages=(
                Message(role="system", content="Look up the schedule before you answer."),
                QUESTION,
            ),
            max_tokens=300,
            tools=(SCHEDULE_TOOL,),
        ),
        good=_calls("coffee"),
    ),
    "after_tool_result": Case(
        LLMRequest(
            messages=(
                QUESTION,
                _lookups("coffee machine"),
                _result("The coffee machine is descaled on Friday afternoon."),
            ),
            max_tokens=300,
            output_schema=ANSWER_SCHEMA,
        ),
        good=_answers(ANSWER_SCHEMA, answer="friday"),
    ),
    "two_tool_calls": Case(
        LLMRequest(
            messages=(
                Message(
                    role="system",
                    content="Look up the schedule before you answer. Look up each item with a call "
                    "of its own, all in one turn.",
                ),
                TWO_QUESTIONS,
            ),
            max_tokens=300,
            tools=(SCHEDULE_TOOL,),
        ),
        good=_calls("coffee", "fridge"),
    ),
    "after_two_results": Case(
        LLMRequest(
            messages=(
                TWO_QUESTIONS,
                _lookups("coffee machine", "fridge"),
                _result("The coffee machine is descaled on Friday."),
                _result("The fridge is cleaned on Monday."),
            ),
            max_tokens=300,
            output_schema=TWO_ANSWERS_SCHEMA,
        ),
        good=_answers(TWO_ANSWERS_SCHEMA, coffee_machine="friday", fridge="monday"),
    ),
    "truncated": Case(
        LLMRequest(messages=(SYSTEM, QUESTION), max_tokens=3), good=lambda r: r.truncated
    ),
    # The prompt leaves room for only a part of the copy, and `max_tokens` is far away.
    "end_of_context": Case(
        LLMRequest(
            messages=(
                Message(role="system", content="Repeat the text of the user word for word."),
                Message(role="user", content=_log(130)),
            ),
            max_tokens=2000,
        ),
        context_tokens=SMALL_CONTEXT,
        good=lambda r: r.truncated and r.usage.output_tokens < 2000,
    ),
    "too_long": Case(
        LLMRequest(messages=long_conversation(), max_tokens=100),
        context_tokens=SMALL_CONTEXT,
        error=TOO_LONG,
    ),
    "unknown_model": Case(
        LLMRequest(messages=(QUESTION,), max_tokens=100), model=UNKNOWN_MODEL, error="status 404"
    ),
}


class _Recorder(httpx.BaseTransport):
    """Passes each request on and keeps the bodies of the last exchange."""

    def __init__(self, inner: httpx.BaseTransport) -> None:
        self._inner = inner
        self.exchange: dict[str, Any] = {}

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        response = self._inner.handle_request(request)
        response.read()
        try:
            received = response.json()
        except ValueError:
            received = response.text
        self.exchange = {
            "body": json.loads(request.content),
            "status": response.status_code,
            "response": received,
        }
        return response

    def close(self) -> None:
        self._inner.close()


def record(model: str, root: Path, transport: httpx.BaseTransport) -> None:
    """Runs every case, then writes the fixtures."""
    recorder = _Recorder(transport)
    fixtures: dict[str, dict[str, Any]] = {}
    for name, case in CASES.items():
        model_id = case.model or model
        case.run(OllamaProvider(model_id, context_tokens=case.context_tokens, transport=recorder))
        fixtures[name] = {
            "model": model_id,
            "context_tokens": case.context_tokens,
            "request": case.request.model_dump(mode="json"),
            **recorder.exchange,
        }
        print(f"{name}: recorded")
    directory = root / model.replace(":", "-")
    directory.mkdir(parents=True, exist_ok=True)
    for name, fixture in fixtures.items():
        text = json.dumps(fixture, indent=2, ensure_ascii=False) + "\n"
        (directory / f"{name}.json").write_text(text, encoding="utf-8")


def main(args: list[str]) -> None:
    if len(args) != 1:
        raise SystemExit("usage: uv run python -m tools.record_ollama MODEL")
    record(args[0], FIXTURES, httpx.HTTPTransport())


if __name__ == "__main__":
    main(sys.argv[1:])
