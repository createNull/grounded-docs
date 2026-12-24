from collections.abc import Sequence

import pytest
from ollama import EmbedResponse

from grounded_docs.llm.adapters import ollama as adapter


class StubClient:
    """Embeds a text "n" as [n] and reports ten tokens a text."""

    def __init__(self) -> None:
        self.requests: list[tuple[str, list[str], bool | None]] = []

    def embed(self, model: str, input: Sequence[str], truncate: bool | None) -> EmbedResponse:
        self.requests.append((model, list(input), truncate))
        return EmbedResponse(
            embeddings=[[float(text)] for text in input], prompt_eval_count=10 * len(input)
        )


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> StubClient:
    stub = StubClient()
    monkeypatch.setattr(adapter, "Client", lambda: stub)
    return stub


def test_batches_keep_the_order_and_never_truncate(client: StubClient) -> None:
    texts = [str(n) for n in range(70)]
    tokens: list[int] = []

    vectors = adapter.OllamaEmbedder("some-model", on_tokens=tokens.append).embed(texts)

    assert vectors == [[float(n)] for n in range(70)]
    assert client.requests == [
        ("some-model", texts[:32], False),
        ("some-model", texts[32:64], False),
        ("some-model", texts[64:], False),
    ]
    assert tokens == [320, 320, 60]


def test_no_text_makes_no_call(client: StubClient) -> None:
    tokens: list[int] = []
    assert adapter.OllamaEmbedder("some-model", on_tokens=tokens.append).embed([]) == []
    assert (client.requests, tokens) == ([], [])


def test_tokens_need_no_hook(client: StubClient) -> None:
    embedder = adapter.OllamaEmbedder("some-model")
    assert (embedder.model_id, embedder.embed(["1"])) == ("some-model", [[1.0]])
