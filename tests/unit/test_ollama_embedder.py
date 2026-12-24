from collections.abc import Sequence

import pytest
from ollama import EmbedResponse

from grounded_docs.llm.adapters import ollama as adapter
from grounded_docs.llm.base import LLMRequest, Message, ProviderError
from grounded_docs.llm.budget import Budget, BudgetExceededError, BudgetGuard, max_input_tokens
from tests.fakes import FakeProvider, reply


class StubClient:
    """Embeds a text "n" as [n]. Reports no token count if `tokens_per_text` is None."""

    tokens_per_text: int | None = 10

    def __init__(self) -> None:
        self.requests: list[tuple[str, list[str], bool | None]] = []

    def embed(self, model: str, input: Sequence[str], truncate: bool | None) -> EmbedResponse:
        self.requests.append((model, list(input), truncate))
        count = None if self.tokens_per_text is None else self.tokens_per_text * len(input)
        return EmbedResponse(embeddings=[[float(text)] for text in input], prompt_eval_count=count)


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


@pytest.mark.parametrize("tokens_per_text", [None, 0])
def test_a_missing_token_count_is_an_error(client: StubClient, tokens_per_text: int | None) -> None:
    client.tokens_per_text = tokens_per_text
    tokens: list[int] = []
    with pytest.raises(ProviderError, match="no input token count for some-model"):
        adapter.OllamaEmbedder("some-model", on_tokens=tokens.append).embed(["1"])
    assert tokens == []


def test_embedding_tokens_count_against_the_budget(client: StubClient) -> None:
    request = LLMRequest(messages=(Message(role="user", content="q"),), max_tokens=10)
    budget = Budget(max_tokens=max_input_tokens(request) + 10, max_seconds=60)
    fake = FakeProvider([reply("never sent")])

    adapter.OllamaEmbedder("some-model", on_tokens=budget.add_tokens).embed(["1"])

    assert budget.used_tokens == 10
    with pytest.raises(BudgetExceededError):
        BudgetGuard(fake, budget).generate(request)
    assert fake.requests == []
