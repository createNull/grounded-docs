"""Stand-ins for the models, so that tests need no model runtime."""

import hashlib
import math
import re
from collections.abc import Callable, Iterable, Sequence

from grounded_docs.domain.usage import Usage
from grounded_docs.llm.base import LLMRequest, LLMResponse, Message, ToolCall
from grounded_docs.retrieval.embedder import DIMENSION, Vector


def pad(*values: float) -> Vector:
    """A vector of the stored dimension that starts with `values`."""
    return [*values, *([0.0] * (DIMENSION - len(values)))]


def _vector(text: str) -> Vector:
    """Each word adds to the position that its hash names, so common words make texts similar."""
    counts = [0.0] * DIMENSION
    for word in re.findall(r"\w+", text.lower()) or [text]:
        digest = hashlib.sha256(word.encode("utf-8")).digest()
        counts[int.from_bytes(digest[:8]) % DIMENSION] += 1.0
    length = math.hypot(*counts)
    return [count / length for count in counts]


class FakeEmbedder:
    """An `Embedder` that records its calls; `on_tokens` gets one token per word."""

    def __init__(self, model_id: str = "fake", on_tokens: Callable[[int], None] | None = None):
        self.model_id = model_id
        self.calls = 0
        self.texts: list[str] = []
        self._on_tokens = on_tokens

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        self.calls += 1
        self.texts += texts
        if self._on_tokens is not None:
            self._on_tokens(sum(len(text.split()) for text in texts))
        return [_vector(text) for text in texts]


def reply(
    content: str = "",
    *tool_calls: ToolCall,
    input_tokens: int = 10,
    output_tokens: int = 5,
    truncated: bool = False,
) -> LLMResponse:
    """A response of a model, for the script of a `FakeProvider`."""
    return LLMResponse(
        message=Message(role="assistant", content=content, tool_calls=tool_calls),
        usage=Usage(input_tokens=input_tokens, output_tokens=output_tokens, latency_ms=100),
        truncated=truncated,
    )


class FakeProvider:
    """An `LLMProvider` that records its requests and plays a script, one item per call; an
    exception in the script is raised."""

    def __init__(
        self, script: Iterable[LLMResponse | Exception], model_id: str = "fake-model"
    ) -> None:
        self.model_id = model_id
        self.requests: list[LLMRequest] = []
        self._script = iter(script)

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        item = next(self._script, None)
        if item is None:
            raise AssertionError(f"the script has no response for call {len(self.requests)}")
        if isinstance(item, Exception):
            raise item
        return item
