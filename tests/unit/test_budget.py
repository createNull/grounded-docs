import time

import pytest

from grounded_docs.llm.base import (
    LLMProvider,
    LLMRequest,
    Message,
    ProviderError,
    ToolCall,
    ToolSpec,
)
from grounded_docs.llm.budget import (
    TEMPLATE_TOKENS,
    Budget,
    BudgetExceededError,
    BudgetGuard,
    max_input_tokens,
)
from tests.fakes import FakeProvider, reply

QUESTION = Message(role="user", content="q")
REQUEST = LLMRequest(messages=(QUESTION,), max_tokens=10)
BOUND = max_input_tokens(REQUEST) + REQUEST.max_tokens


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_the_token_cap_allows_an_equal_total_and_refuses_one_more() -> None:
    budget = Budget(max_tokens=100, max_seconds=60)
    budget.add_tokens(40)
    budget.check(60)
    with pytest.raises(BudgetExceededError, match="cap of 100 .* 40 used.*could take 61"):
        budget.check(61)
    assert budget.used_tokens == 40


def test_the_time_cap_refuses_from_the_moment_it_is_reached() -> None:
    clock = FakeClock()
    budget = Budget(max_tokens=100, max_seconds=60, clock=clock)
    clock.now += 59.9
    budget.check(1)
    clock.now = 1060.0
    with pytest.raises(BudgetExceededError, match="time cap of 60 s.*60.0 s used.*could take 1"):
        budget.check(1)


def test_the_default_clock_counts_waiting_time() -> None:
    budget = Budget(max_tokens=100, max_seconds=0.01)
    time.sleep(0.02)
    with pytest.raises(BudgetExceededError, match="time cap"):
        budget.check(1)


def test_the_time_starts_when_the_budget_is_made() -> None:
    clock = FakeClock()
    fake = FakeProvider([reply("late")])
    guard = BudgetGuard(fake, Budget(max_tokens=10_000, max_seconds=60, clock=clock))
    clock.now += 60
    with pytest.raises(BudgetExceededError):
        guard.generate(REQUEST)
    assert fake.requests == []


def test_the_bound_of_a_call_is_checked_and_its_actual_tokens_are_recorded() -> None:
    budget = Budget(max_tokens=BOUND, max_seconds=60)
    response = reply("a", input_tokens=7, output_tokens=2)
    guard: LLMProvider = BudgetGuard(FakeProvider([response], model_id="m"), budget)

    assert guard.model_id == "m"
    assert guard.generate(REQUEST) == response
    assert budget.used_tokens == 9


def test_the_tokens_of_all_calls_add_up_until_the_cap() -> None:
    budget = Budget(max_tokens=BOUND + 24, max_seconds=60)
    fake = FakeProvider([reply(input_tokens=7, output_tokens=1) for _ in range(5)])
    guard = BudgetGuard(fake, budget)
    for used in (8, 16, 24, 32):
        guard.generate(REQUEST)
        assert budget.used_tokens == used
    with pytest.raises(BudgetExceededError):
        guard.generate(REQUEST)
    assert len(fake.requests) == 4


def test_a_refused_call_does_not_reach_the_provider_and_changes_nothing() -> None:
    budget = Budget(max_tokens=BOUND - 1, max_seconds=60)
    fake = FakeProvider([reply("never sent")])
    with pytest.raises(BudgetExceededError):
        BudgetGuard(fake, budget).generate(REQUEST)
    assert (fake.requests, budget.used_tokens) == ([], 0)


def test_a_failing_provider_adds_no_tokens() -> None:
    budget = Budget(max_tokens=10_000, max_seconds=60)
    error = ProviderError("down")
    with pytest.raises(ProviderError) as caught:
        BudgetGuard(FakeProvider([error]), budget).generate(REQUEST)
    assert caught.value is error
    assert budget.used_tokens == 0


def test_guards_of_two_providers_share_one_budget() -> None:
    budget = Budget(max_tokens=BOUND + 15, max_seconds=60)
    agent = FakeProvider([reply(input_tokens=10, output_tokens=6)], model_id="agent")
    validator = FakeProvider([reply()], model_id="validator")
    BudgetGuard(agent, budget).generate(REQUEST)
    with pytest.raises(BudgetExceededError):
        BudgetGuard(validator, budget).generate(REQUEST)
    assert validator.requests == []


@pytest.mark.parametrize(
    "grown",
    [
        LLMRequest(messages=(QUESTION, QUESTION), max_tokens=10),
        LLMRequest(
            messages=(QUESTION,),
            max_tokens=10,
            tools=(ToolSpec(name="t", description="d", parameters={}),),
        ),
        LLMRequest(messages=(QUESTION,), max_tokens=10, output_schema={"type": "object"}),
        LLMRequest(
            messages=(
                Message(
                    role="assistant", content="q", tool_calls=(ToolCall(name="t", arguments={}),)
                ),
            ),
            max_tokens=10,
        ),
    ],
    ids=["message", "tool", "output schema", "tool call"],
)
def test_the_input_bound_grows_with_the_request(grown: LLMRequest) -> None:
    base = LLMRequest(messages=(Message(role=grown.messages[0].role, content="q"),), max_tokens=10)
    assert max_input_tokens(grown) > max_input_tokens(base)


def test_the_input_bound_leaves_room_for_the_chat_template() -> None:
    # The Ministral 3 template makes 554 tokens of a request with only the user message "q".
    assert max_input_tokens(REQUEST) > 554 + 400


def test_the_input_bound_counts_bytes_not_characters() -> None:
    def bound(content: str) -> int:
        message = Message(role="user", content=content)
        return max_input_tokens(LLMRequest(messages=(message,), max_tokens=10))

    assert bound("é€😀") - bound("abc") == len("é€😀".encode()) - 3


def test_the_input_bound_covers_the_bytes_of_every_text() -> None:
    texts = ["système " * 20, "question ☂", "name_of_tool", "what it does", "Ω" * 50, "result"]
    request = LLMRequest(
        messages=(
            Message(role="system", content=texts[0]),
            Message(role="user", content=texts[1]),
            Message(
                role="assistant",
                content="",
                tool_calls=(ToolCall(name=texts[2], arguments={"query": texts[4]}),),
            ),
            Message(role="tool", content=texts[5], tool_name=texts[2]),
        ),
        max_tokens=10,
        tools=(ToolSpec(name=texts[2], description=texts[3], parameters={"title": texts[4]}),),
    )
    every = [*texts, texts[2], texts[2], texts[4]]
    size = sum(len(text.encode()) for text in every)
    assert max_input_tokens(request) >= size + TEMPLATE_TOKENS
