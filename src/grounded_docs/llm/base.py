"""The provider-neutral types of a model call. Adapters translate them to and from each SDK."""

from typing import Literal, Protocol, Self

from pydantic import BaseModel, ConfigDict, Field, JsonValue, model_validator

from grounded_docs.domain.usage import Usage


class ProviderError(Exception):
    """The model runtime failed or gave an unusable answer. Adapters translate their SDK's errors
    to it."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class ToolSpec(_Strict):
    """A tool that the model may call."""

    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    parameters: dict[str, JsonValue]  # a JSON schema


class ToolCall(_Strict):
    """No ID: Ollama links a result to its call only by the tool's name and the order."""

    name: str = Field(min_length=1)
    arguments: dict[str, JsonValue]


class Message(_Strict):
    role: Literal["system", "user", "assistant", "tool"]
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_name: str | None = Field(default=None, min_length=1)  # the tool whose result this is

    @model_validator(mode="after")
    def _tool_fields_match_the_role(self) -> Self:
        if self.tool_calls and self.role != "assistant":
            raise ValueError(f"tool_calls need the role assistant, not {self.role}")
        if (self.tool_name is not None) != (self.role == "tool"):
            raise ValueError("tool_name is for the role tool, which needs it")
        return self


class LLMRequest(_Strict):
    messages: tuple[Message, ...] = Field(min_length=1)
    max_tokens: int = Field(gt=0)  # the most that the model may generate
    tools: tuple[ToolSpec, ...] = ()
    output_schema: dict[str, JsonValue] | None = None

    @model_validator(mode="after")
    def _not_both_tools_and_output_schema(self) -> Self:
        if self.tools and self.output_schema is not None:
            raise ValueError(
                "tools and output_schema cannot go into one request: "
                "a model then never calls a tool"
            )
        return self


class LLMResponse(_Strict):
    """With an `output_schema`, `message.content` holds the JSON text. The caller validates it with
    its own Pydantic model, because the repair turn needs that error message."""

    message: Message  # the agent loop appends it to the next request as it is
    usage: Usage
    truncated: bool  # stopped at max_tokens or at the end of the context: content is incomplete

    @model_validator(mode="after")
    def _message_is_from_the_assistant(self) -> Self:
        if self.message.role != "assistant":
            raise ValueError(f"a response is from the assistant, not {self.message.role}")
        return self


class LLMProvider(Protocol):
    @property
    def model_id(self) -> str: ...

    def generate(self, request: LLMRequest) -> LLMResponse:
        """The next message of the conversation; raises `ProviderError`."""
        ...
