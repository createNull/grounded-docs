from collections.abc import Sequence

import httpx
import pytest
from ollama import Client, EmbedResponse, ResponseError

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
    monkeypatch.setattr(adapter, "Client", lambda timeout: stub)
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


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ConnectionError("no server"), "not reachable.*ollama serve"),
        (ResponseError('{"error": "model not found"}', 404), "status 404: model not found"),
        (httpx.ReadTimeout("slow"), "did not answer in time"),
        (httpx.ReadError("reset"), "call to Ollama failed.*reset"),
    ],
)
def test_client_errors_become_provider_errors_without_a_retry(
    client: StubClient, monkeypatch: pytest.MonkeyPatch, error: Exception, message: str
) -> None:
    calls: list[int] = []

    def fail(model: str, input: Sequence[str], truncate: bool | None) -> EmbedResponse:
        calls.append(1)
        raise error

    monkeypatch.setattr(client, "embed", fail)

    with pytest.raises(ProviderError, match=message) as caught:
        adapter.OllamaEmbedder("some-model").embed(["1"])

    assert caught.value.__cause__ is error
    assert len(calls) == 1


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="<html>"),
        httpx.Response(200, json=[]),
        httpx.Response(200, json={"model": "m"}),
        httpx.Response(500, json=[]),
    ],
)
def test_an_unusable_body_is_a_provider_error(
    monkeypatch: pytest.MonkeyPatch, response: httpx.Response
) -> None:
    transport = httpx.MockTransport(lambda request: response)
    real = Client
    monkeypatch.setattr(adapter, "Client", lambda timeout: real(transport=transport))
    with pytest.raises(ProviderError, match="call to Ollama failed"):
        adapter.OllamaEmbedder("some-model").embed(["1"])


def test_the_call_has_a_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    limits: list[dict[str, float]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        limits.append(request.extensions["timeout"])
        return httpx.Response(200, json={"embeddings": [[1.0]], "prompt_eval_count": 1})

    real = Client
    monkeypatch.setattr(
        adapter,
        "Client",
        lambda timeout: real(timeout=timeout, transport=httpx.MockTransport(handler)),
    )
    adapter.OllamaEmbedder("some-model").embed(["1"])
    assert [limit["read"] for limit in limits] == [300.0]


def test_embedding_tokens_count_against_the_budget(client: StubClient) -> None:
    request = LLMRequest(messages=(Message(role="user", content="q"),), max_tokens=10)
    budget = Budget(max_tokens=max_input_tokens(request) + 10, max_seconds=60)
    fake = FakeProvider([reply("never sent")])

    adapter.OllamaEmbedder("some-model", on_tokens=budget.add_tokens).embed(["1"])

    assert budget.used_tokens == 10
    with pytest.raises(BudgetExceededError):
        BudgetGuard(fake, budget).generate(request)
    assert fake.requests == []
