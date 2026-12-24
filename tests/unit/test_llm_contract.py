"""What every caller may rely on from an `LLMProvider`, on the recorded responses of the models."""

import json

import jsonschema
import pytest

from grounded_docs.domain.usage import Usage
from grounded_docs.llm.base import LLMRequest, LLMResponse, Message, ProviderError
from grounded_docs.llm.budget import Budget, BudgetGuard, max_input_tokens
from tests.replay import Replay, replay
from tools.record_ollama import AGENT_MODELS, CASES, FIXTURES

ANSWERED = [name for name, case in CASES.items() if case.error is None]
FAILING = [name for name, case in CASES.items() if case.error is not None]
WITH_SCHEMA = [name for name in ANSWERED if CASES[name].request.output_schema is not None]
# The agent models must be recorded; the recordings of another model are tested too.
RECORDED = sorted(
    {model.replace(":", "-") for model in AGENT_MODELS}
    | {path.name for path in FIXTURES.glob("*") if path.is_dir()}
)


@pytest.fixture(params=RECORDED)
def directory(request: pytest.FixtureRequest) -> str:
    return str(request.param)


def _replay(directory: str, name: str) -> Replay:
    return replay(FIXTURES / directory / f"{name}.json")


def _answer(directory: str, name: str) -> tuple[Replay, LLMResponse]:
    recorded = _replay(directory, name)
    return recorded, recorded.provider.generate(recorded.case.request)


def _guard(recorded: Replay) -> tuple[BudgetGuard, Budget]:
    budget = Budget(max_tokens=1_000_000, max_seconds=60)
    return BudgetGuard(recorded.provider, budget), budget


@pytest.mark.parametrize("name", CASES)
def test_recorded_responses(directory: str, name: str) -> None:
    _replay(directory, name).check()


def test_every_recorded_file_is_a_known_case() -> None:
    assert {path.stem for path in FIXTURES.glob("*/*.json")} <= set(CASES)


@pytest.mark.parametrize("name", ANSWERED)
def test_the_model_id_names_the_model_that_answered(directory: str, name: str) -> None:
    recorded = _replay(directory, name)
    guard, _ = _guard(recorded)

    assert recorded.provider.model_id == guard.model_id == recorded.fixture["response"]["model"]
    assert guard.model_id.replace(":", "-") == directory


@pytest.mark.parametrize("name", ANSWERED)
def test_the_usage_is_whole_and_within_the_limits(directory: str, name: str) -> None:
    recorded, response = _answer(directory, name)
    request, received = recorded.case.request, recorded.fixture["response"]

    # The input tokens include those that Ollama had in its cache.
    assert response.usage == Usage(
        input_tokens=received["prompt_eval_count"],
        output_tokens=received["eval_count"],
        latency_ms=received["total_duration"] // 1_000_000,
    )
    assert 0 < response.usage.input_tokens <= max_input_tokens(request)
    assert 0 < response.usage.output_tokens <= request.max_tokens
    assert response.usage.latency_ms > 0


@pytest.mark.parametrize("name", ANSWERED)
def test_truncated_tells_if_the_answer_is_incomplete(directory: str, name: str) -> None:
    _, response = _answer(directory, name)

    assert response.truncated == (name in ("truncated", "end_of_context"))


@pytest.mark.parametrize("name", ANSWERED)
def test_tool_calls_fit_the_tools_of_the_request(directory: str, name: str) -> None:
    recorded, response = _answer(directory, name)
    schemas = {tool.name: tool.parameters for tool in recorded.case.request.tools}

    for call in response.message.tool_calls:  # none at all without tools
        assert call.name in schemas
        jsonschema.validate(call.arguments, schemas[call.name])


@pytest.mark.parametrize("name", WITH_SCHEMA)
def test_the_content_fits_the_output_schema(directory: str, name: str) -> None:
    recorded, response = _answer(directory, name)
    schema = recorded.case.request.output_schema
    assert schema is not None

    jsonschema.validate(json.loads(response.message.content), schema)


@pytest.mark.parametrize("name", ANSWERED)
def test_an_answer_goes_into_the_next_request_as_it_is(directory: str, name: str) -> None:
    recorded, response = _answer(directory, name)
    old = recorded.case.request
    calls = response.message.tool_calls
    results = tuple(
        Message(role="tool", content=f"result {n}", tool_name=call.name)
        for n, call in enumerate(calls)
    )
    request = LLMRequest(
        messages=(*old.messages, response.message, *results),
        max_tokens=old.max_tokens,
        tools=old.tools,
        output_schema=old.output_schema,
    )

    recorded.provider.generate(request)

    sent = recorded.bodies[-1]["messages"][len(old.messages) :]
    received = recorded.fixture["response"]["message"]
    assert sent[0]["content"] == received.get("content", "")
    assert [call["function"] for call in sent[0].get("tool_calls", [])] == [
        {"name": call["function"]["name"], "arguments": call["function"]["arguments"]}
        for call in received.get("tool_calls", [])
    ]
    assert sent[1:] == [
        {"role": "tool", "content": f"result {n}", "tool_name": call.name}
        for n, call in enumerate(calls)
    ]


@pytest.mark.parametrize("name", ANSWERED)
def test_a_guarded_answer_uses_its_tokens(directory: str, name: str) -> None:
    recorded = _replay(directory, name)
    guard, budget = _guard(recorded)

    usage = guard.generate(recorded.case.request).usage

    assert budget.used_tokens == usage.input_tokens + usage.output_tokens


@pytest.mark.parametrize("name", FAILING)
def test_a_guarded_error_is_passed_on_and_uses_no_tokens(directory: str, name: str) -> None:
    recorded = _replay(directory, name)
    guard, budget = _guard(recorded)

    with pytest.raises(ProviderError, match=recorded.case.error):
        guard.generate(recorded.case.request)

    assert budget.used_tokens == 0
