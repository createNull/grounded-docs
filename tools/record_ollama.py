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
SMALL_CONTEXT = 2048
TOO_LONG = "status 400.*context"  # the error for a prompt over the context

SYSTEM = Message(role="system", content="You help the staff of an office. Be brief.")
QUESTION = Message(role="user", content="When is the coffee machine in the kitchen descaled?")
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


def long_conversation() -> tuple[Message, ...]:
    """Several long messages, together far over `SMALL_CONTEXT` tokens."""
    log = "".join(f"Line {n}: the log rotation job finished without errors. " for n in range(70))
    turns = tuple(
        message
        for part in ("first", "second", "third")
        for message in (
            Message(role="user", content=f"Here is the {part} log file. {log}"),
            Message(role="assistant", content=f"I have read the {part} log file."),
        )
    )
    return (SYSTEM, *turns, Message(role="user", content="Did any job fail?"))


def _fits_the_schema(response: LLMResponse) -> bool:
    jsonschema.validate(json.loads(response.message.content), ANSWER_SCHEMA)
    return True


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
        good=lambda r: [call.name for call in r.message.tool_calls] == [SCHEDULE_TOOL.name],
    ),
    "after_tool_result": Case(
        LLMRequest(
            messages=(
                QUESTION,
                Message(
                    role="assistant",
                    content="",
                    tool_calls=(
                        ToolCall(name=SCHEDULE_TOOL.name, arguments={"item": "coffee machine"}),
                    ),
                ),
                Message(
                    role="tool",
                    content="The coffee machine is descaled on Friday afternoon.",
                    tool_name=SCHEDULE_TOOL.name,
                ),
            ),
            max_tokens=300,
            output_schema=ANSWER_SCHEMA,
        ),
        good=_fits_the_schema,
    ),
    "truncated": Case(
        LLMRequest(messages=(SYSTEM, QUESTION), max_tokens=3), good=lambda r: r.truncated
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
