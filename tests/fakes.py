"""Stand-ins for the models, so that tests need no model runtime."""

import hashlib
import math
import re
from collections.abc import Callable, Sequence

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
