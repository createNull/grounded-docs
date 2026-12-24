from typing import Any

import pytest
from pydantic import ValidationError

from grounded_docs.domain.usage import Usage
from grounded_docs.llm.base import LLMRequest, LLMResponse, Message, ToolCall, ToolSpec

USAGE = Usage(input_tokens=1, output_tokens=2, latency_ms=3)


@pytest.mark.parametrize(
    "fields",
    [
        {"role": "system", "content": "s"},
        {"role": "user", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "assistant", "content": "", "tool_calls": (ToolCall(name="t", arguments={}),)},
        {"role": "tool", "content": "r", "tool_name": "t"},
    ],
)
def test_messages_that_fit_their_role(fields: dict[str, Any]) -> None:
    Message.model_validate(fields)


@pytest.mark.parametrize("role", ["system", "user", "tool"])
def test_only_the_assistant_calls_tools(role: str) -> None:
    fields: dict[str, Any] = {
        "role": role,
        "content": "c",
        "tool_calls": (ToolCall(name="t", arguments={}),),
    }
    if role == "tool":
        fields["tool_name"] = "t"
    with pytest.raises(ValidationError, match="tool_calls need the role assistant"):
        Message.model_validate(fields)


@pytest.mark.parametrize(
    "fields",
    [
        {"role": "tool", "content": "r"},
        {"role": "system", "content": "c", "tool_name": "t"},
        {"role": "user", "content": "c", "tool_name": "t"},
        {"role": "assistant", "content": "c", "tool_name": "t"},
    ],
)
def test_tool_name_goes_with_the_tool_role_only(fields: dict[str, Any]) -> None:
    with pytest.raises(ValidationError, match="tool_name is for the role tool"):
        Message.model_validate(fields)


@pytest.mark.parametrize("role", ["system", "user", "tool"])
def test_a_response_is_from_the_assistant(role: str) -> None:
    name = "t" if role == "tool" else None
    message = Message.model_validate({"role": role, "content": "c", "tool_name": name})
    with pytest.raises(ValidationError, match="a response is from the assistant"):
        LLMResponse(message=message, usage=USAGE, truncated=False)


@pytest.mark.parametrize(
    ("messages", "max_tokens"),
    [((), 10), ((Message(role="user", content="q"),), 0)],
)
def test_a_request_needs_a_message_and_a_positive_max_tokens(
    messages: tuple[Message, ...], max_tokens: int
) -> None:
    with pytest.raises(ValidationError):
        LLMRequest(messages=messages, max_tokens=max_tokens)


def test_tools_and_an_output_schema_do_not_go_together() -> None:
    message = Message(role="user", content="q")
    tool = ToolSpec(name="t", description="d", parameters={})
    LLMRequest(messages=(message,), max_tokens=10, tools=(tool,))
    LLMRequest(messages=(message,), max_tokens=10, output_schema={})
    with pytest.raises(ValidationError, match="a model then never calls a tool"):
        LLMRequest(messages=(message,), max_tokens=10, tools=(tool,), output_schema={})


def test_unknown_fields_and_other_types_are_errors() -> None:
    fields = {"messages": (Message(role="user", content="q"),), "max_tokens": 10}
    LLMRequest.model_validate(fields)
    for wrong in ({"max_token": 5}, {"max_tokens": "10"}):
        with pytest.raises(ValidationError):
            LLMRequest.model_validate(fields | wrong)


def test_requests_are_frozen() -> None:
    request = LLMRequest(messages=(Message(role="user", content="q"),), max_tokens=10)
    with pytest.raises(ValidationError, match="frozen"):
        request.max_tokens = 20  # type: ignore[misc]


def test_a_response_must_say_if_it_is_truncated() -> None:
    message = Message(role="assistant", content="c")
    with pytest.raises(ValidationError, match="truncated"):
        LLMResponse.model_validate({"message": message, "usage": USAGE})


def test_tool_specs_and_calls_need_names() -> None:
    with pytest.raises(ValidationError):
        ToolSpec(name="", description="d", parameters={})
    with pytest.raises(ValidationError):
        ToolSpec(name="n", description="", parameters={})
    with pytest.raises(ValidationError):
        ToolCall(name="", arguments={})


def test_a_tool_call_round_trips_through_json() -> None:
    call = ToolCall(
        name="search_docs",
        arguments={"query": "retry", "k": 3, "f": 0.5, "n": None, "deep": [True, {"a": []}]},
    )
    message = Message(role="assistant", content="", tool_calls=(call,))
    assert Message.model_validate_json(message.model_dump_json()) == message


@pytest.mark.parametrize("field", ["input_tokens", "output_tokens", "latency_ms"])
def test_usage_counts_are_not_negative(field: str) -> None:
    fields = {"input_tokens": 0, "output_tokens": 0, "latency_ms": 0}
    Usage.model_validate(fields)
    for wrong in (-1, "1"):
        with pytest.raises(ValidationError):
            Usage.model_validate(fields | {field: wrong})
