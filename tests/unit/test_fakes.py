import math

import pytest

from grounded_docs.llm.base import LLMProvider, LLMRequest, Message, ToolCall
from grounded_docs.retrieval.embedder import DIMENSION
from tests.fakes import FakeEmbedder, FakeProvider, reply


def test_fake_vectors_are_repeatable_unit_vectors_and_alike_for_common_words() -> None:
    texts = ["the retry limit", "retry limit", "something else entirely"]
    first, near, far = FakeEmbedder().embed(texts)

    assert FakeEmbedder().embed(texts) == [first, near, far]
    assert len(first) == DIMENSION
    assert math.hypot(*first) == pytest.approx(1.0)
    assert math.sumprod(first, near) > math.sumprod(first, far)


def ask(text: str) -> LLMRequest:
    return LLMRequest(messages=(Message(role="user", content=text),), max_tokens=10)


def test_fake_provider_plays_its_script_in_order_and_records_the_requests() -> None:
    call = ToolCall(name="search_docs", arguments={"query": "retry", "k": 3})
    first, second = reply("", call), reply("done")
    fake = FakeProvider([first, second])
    provider: LLMProvider = fake

    assert provider.model_id == "fake-model"
    assert provider.generate(ask("a")) == first
    assert provider.generate(ask("b")) == second
    assert fake.requests == [ask("a"), ask("b")]
    assert first.message.tool_calls == (call,)


def test_fake_provider_passes_a_malformed_output_through_unchanged() -> None:
    response = FakeProvider([reply('{"status": ')]).generate(ask("a"))
    assert response.message.content == '{"status": '


def test_fake_provider_raises_a_scripted_exception_and_goes_on() -> None:
    error = ConnectionError("down")
    fake = FakeProvider([error, reply("back")])

    with pytest.raises(ConnectionError) as caught:
        fake.generate(ask("a"))

    assert caught.value is error
    assert fake.generate(ask("b")).message.content == "back"


def test_fake_provider_fails_clearly_after_the_end_of_its_script() -> None:
    fake = FakeProvider([reply("only")])
    fake.generate(ask("a"))
    with pytest.raises(AssertionError, match="no response for call 2"):
        fake.generate(ask("b"))
