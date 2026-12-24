"""Models served by the local Ollama. The client reads the host from OLLAMA_HOST."""

from collections.abc import Callable, Sequence
from itertools import batched

from ollama import Client

BATCH_SIZE = 32


def _ignore_tokens(tokens: int) -> None:
    pass


class OllamaEmbedder:
    """`on_tokens` gets the input tokens of each batch; BudgetGuard will count them there."""

    def __init__(self, model_id: str, on_tokens: Callable[[int], None] = _ignore_tokens) -> None:
        self.model_id = model_id
        self._on_tokens = on_tokens
        self._client = Client()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(texts, BATCH_SIZE, strict=False):  # the last one may be short
            # truncate=False: a text over the model's limit is an error, not cut silently.
            response = self._client.embed(model=self.model_id, input=batch, truncate=False)
            self._on_tokens(response.prompt_eval_count or 0)
            vectors += [list(vector) for vector in response.embeddings]
        return vectors
