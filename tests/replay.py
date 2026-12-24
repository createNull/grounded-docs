"""Plays a recorded response of a model to the adapter, without a model."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from grounded_docs.llm.adapters.ollama import OllamaProvider
from tools.record_ollama import CASES, Case


@dataclass(frozen=True)
class Replay:
    case: Case
    fixture: dict[str, Any]
    provider: OllamaProvider  # answers every request with the recorded response
    bodies: list[dict[str, Any]]  # what the provider sent

    def check(self) -> None:
        """The case ends as it must, and the body sent is the recorded one."""
        self.case.run(self.provider)
        assert self.bodies == [self.fixture["body"]]


def replay(path: Path) -> Replay:
    """The recording of the case that `path` is named after."""
    assert path.is_file(), f"not recorded: {path}; run `uv run python -m tools.record_ollama MODEL`"
    fixture = json.loads(path.read_text(encoding="utf-8"))
    case = CASES[path.stem]
    assert fixture["request"] == case.request.model_dump(mode="json"), "record it again"
    assert fixture["context_tokens"] == case.context_tokens, "record it again"
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        received = fixture["response"]
        if isinstance(received, str):
            return httpx.Response(fixture["status"], text=received)
        return httpx.Response(fixture["status"], json=received)

    provider = OllamaProvider(
        fixture["model"],
        context_tokens=fixture["context_tokens"],
        transport=httpx.MockTransport(handler),
    )
    return Replay(case, fixture, provider, bodies)
