"""Models served by the local Ollama. The client reads the host from OLLAMA_HOST."""

from collections.abc import Callable, Sequence
from itertools import batched

from ollama import Client

from grounded_docs.llm.base import ProviderError

BATCH_SIZE = 32


def _ignore_tokens(tokens: int) -> None:
    pass


class OllamaEmbedder:
    """`on_tokens` gets the input tokens of each batch; `Budget.add_tokens` can be that hook.
    A response without a token count is a `ProviderError`, as no budget would notice it."""

    def __init__(self, model_id: str, on_tokens: Callable[[int], None] = _ignore_tokens) -> None:
        self.model_id = model_id
        self._on_tokens = on_tokens
        self._client = Client()

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(texts, BATCH_SIZE, strict=False):  # the last one may be short
            # truncate=False: a text over the model's limit is an error, not cut silently.
            response = self._client.embed(model=self.model_id, input=batch, truncate=False)
            if not response.prompt_eval_count:  # missing or 0, and no text takes 0 tokens
                raise ProviderError(f"Ollama reported no input token count for {self.model_id}")
            self._on_tokens(response.prompt_eval_count)
            vectors += [list(vector) for vector in response.embeddings]
        return vectors
