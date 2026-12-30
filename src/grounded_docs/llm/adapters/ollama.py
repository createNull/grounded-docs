"""Models served by the local Ollama. The client reads the host from OLLAMA_HOST."""

import re
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from itertools import batched
from time import sleep

import httpx
from ollama import ChatResponse, Client, ResponseError
from pydantic import JsonValue

from grounded_docs.domain.usage import Usage
from grounded_docs.llm.base import (
    LLMRequest,
    LLMResponse,
    Message,
    ProviderError,
    ToolCall,
)

BATCH_SIZE = 32
CONTEXT_TOKENS = 8192  # the size that the models were measured with (ADR-0004)
MAX_SECONDS = 300.0  # for the answer to one call; the client's own default waits forever
CONNECT_SECONDS = 5.0
RETRY_PAUSES = (0.5, 1.0)  # seconds, so 3 attempts in total
NOT_REACHABLE = "Ollama is not reachable; start the Ollama app or run `ollama serve`"
# Ollama pastes a message into the chat template, and the tokenizer then reads such text as the
# model's own control tokens: a document could end its message and write one of the system. The
# live tests check this pattern against the vocabulary of our models.
_CONTROL_TOKEN = re.compile(
    r"<(?=\||/?(?:s|unk|pad|think|tool_call|tool_response|tts_\w+|SPECIAL_\d+)>)"  # <|im_end|>
    r"|\[(?=/?[A-Z][A-Z_]*\])"  # [INST]
)


def _ignore_tokens(tokens: int) -> None:
    pass


@contextmanager
def _provider_errors() -> Iterator[None]:
    """Translates the errors of the client, and those that it lets through: from httpx, and from a
    body that is not the JSON it expects. Wrap only the call, or a bug of ours looks like one."""
    try:
        yield
    except ConnectionError as error:
        raise ProviderError(NOT_REACHABLE) from error
    except ResponseError as error:
        message = f"Ollama failed with status {error.status_code}: {error.error}"
        raise ProviderError(message) from error
    except httpx.TimeoutException as error:
        raise ProviderError(f"Ollama did not answer in time ({type(error).__name__})") from error
    except (httpx.HTTPError, ValueError, TypeError, AttributeError) as error:
        message = f"the call to Ollama failed ({type(error).__name__}): {error}"
        raise ProviderError(message) from error


class _RawClient(Client):
    """`Client.chat` has no `truncate`, and it drops parts of a tool's JSON schema, such as
    `minimum` and nested `properties`. So we send the body ourselves and keep the client's host and
    error handling."""

    def post_chat(self, body: dict[str, object]) -> httpx.Response:
        response: httpx.Response = self._request_raw(  # type: ignore[no-untyped-call]
            "POST", "/api/chat", json=body
        )
        return response


def _as_text(value: JsonValue) -> JsonValue:
    """The same with a zero-width space in all that looks like a control token, which keeps it
    text. `visible_text` takes the space out again, so a quote can still be checked."""
    match value:
        case str():
            return _CONTROL_TOKEN.sub("\\g<0>\u200b", value)
        case list():
            return [_as_text(item) for item in value]
        case dict():
            return {str(_as_text(key)): _as_text(item) for key, item in value.items()}
        case _:
            return value


def _message_body(message: Message) -> dict[str, object]:
    body: dict[str, object] = {"role": message.role, "content": _as_text(message.content)}
    if message.tool_calls:
        body["tool_calls"] = [
            {"function": {"name": _as_text(call.name), "arguments": _as_text(call.arguments)}}
            for call in message.tool_calls
        ]
    if message.tool_name is not None:
        body["tool_name"] = _as_text(message.tool_name)
    return body


def _response(raw: httpx.Response, model_id: str) -> LLMResponse:
    try:
        chat = ChatResponse.model_validate(raw.json())
        # "load", "unload" or nothing mean that the model did not answer.
        if chat.done_reason not in ("stop", "length"):
            raise ProviderError(f"{model_id} gave no answer: done_reason is {chat.done_reason!r}")
        # Ollama leaves out a count of 0, and no real answer takes 0 tokens or 0 time.
        if not (chat.prompt_eval_count and chat.eval_count and chat.total_duration):
            raise ProviderError(f"Ollama reported no token count or duration for {model_id}")
        calls = tuple(
            ToolCall(name=call.function.name, arguments=dict(call.function.arguments))
            for call in chat.message.tool_calls or ()
        )
        return LLMResponse(
            message=Message(role="assistant", content=chat.message.content or "", tool_calls=calls),
            usage=Usage(
                input_tokens=chat.prompt_eval_count,
                output_tokens=chat.eval_count,
                latency_ms=chat.total_duration // 1_000_000,  # from nanoseconds
            ),
            truncated=chat.done_reason == "length",
        )
    except ValueError as error:  # not JSON, or not the expected fields
        raise ProviderError(f"Ollama sent an unusable response for {model_id}: {error}") from error


class OllamaProvider:
    """An `LLMProvider` for one local chat model. `transport` replaces the network in tests and in
    the recorder. A prompt over `context_tokens` is a `ProviderError`."""

    def __init__(
        self,
        model_id: str,
        *,
        context_tokens: int = CONTEXT_TOKENS,
        max_seconds: float = MAX_SECONDS,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model_id = model_id
        self._context_tokens = context_tokens
        timeout = httpx.Timeout(max_seconds, connect=CONNECT_SECONDS)
        self._client = _RawClient(timeout=timeout, transport=transport)

    def generate(self, request: LLMRequest) -> LLMResponse:
        with _provider_errors():
            raw = self._send(self._body(request))
        return _response(raw, self.model_id)

    def _send(self, body: dict[str, object]) -> httpx.Response:
        # Only a failed connection is tried again. After a timeout or an HTTP error the first call
        # may have used tokens that no budget sees.
        for pause in RETRY_PAUSES:
            try:
                return self._client.post_chat(body)
            except ConnectionError:
                sleep(pause)
        return self._client.post_chat(body)

    def _body(self, request: LLMRequest) -> dict[str, object]:
        body: dict[str, object] = {
            "model": self.model_id,
            "messages": [_message_body(message) for message in request.messages],
            "stream": False,
            "think": False,
            # By default Ollama drops the oldest messages of a prompt over the context, and the
            # response does not say so. This makes it an error 400.
            "truncate": False,
            "options": {
                "temperature": 0,
                "seed": 1,
                "presence_penalty": 0,
                "num_ctx": self._context_tokens,
                "num_predict": request.max_tokens,
            },
        }
        if request.tools:
            body["tools"] = [
                {"type": "function", "function": tool.model_dump()} for tool in request.tools
            ]
        if request.output_schema is not None:
            body["format"] = request.output_schema
        return body


class OllamaEmbedder:
    """`on_tokens` gets the input tokens of each batch; `Budget.add_tokens` can be that hook.
    A response without a token count is a `ProviderError`, as no budget would notice it."""

    def __init__(self, model_id: str, on_tokens: Callable[[int], None] = _ignore_tokens) -> None:
        self.model_id = model_id
        self._on_tokens = on_tokens
        self._client = Client(timeout=httpx.Timeout(MAX_SECONDS, connect=CONNECT_SECONDS))

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for batch in batched(texts, BATCH_SIZE, strict=False):  # the last one may be short
            # truncate=False: a text over the model's limit is an error, not cut silently.
            with _provider_errors():
                response = self._client.embed(model=self.model_id, input=batch, truncate=False)
            if not response.prompt_eval_count:  # missing or 0, and no text takes 0 tokens
                raise ProviderError(f"Ollama reported no input token count for {self.model_id}")
            self._on_tokens(response.prompt_eval_count)
            vectors += [list(vector) for vector in response.embeddings]
        return vectors
