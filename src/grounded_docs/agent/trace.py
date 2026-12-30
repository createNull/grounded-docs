"""What happened while one question was answered: each model call, tool call, check of a claim and
review of a draft, so that a person can see why a claim was dropped."""

import logging
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from grounded_docs.agent.draft import Purpose
from grounded_docs.agent.tools import ErrorCode
from grounded_docs.domain.answer import Answer, Status
from grounded_docs.domain.usage import Usage
from grounded_docs.llm.base import LLMResponse, Message, ToolCall
from grounded_docs.validate.evidence import Evidence

Step = Literal["search", "answer", "repair"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class _Span(_Strict):
    start_ms: int  # after the start of the question
    duration_ms: int  # as the loop saw it; `Usage.latency_ms` is what the runtime reports
    error: str | None  # the exception that ended it


class ModelSpan(_Span):
    kind: Literal["model"] = "model"
    step: Step
    model_id: str
    prompt_version: str
    sent_messages: int  # how many of `Trace.messages` the request had, from the start
    response: LLMResponse | None


class ToolSpan(_Span):
    kind: Literal["tool"] = "tool"
    call: ToolCall
    result_bytes: int | None  # the UTF-8 size of the content
    result_error: ErrorCode | None  # a mistake of the model, which it can correct


class CheckSpan(_Span):
    """One check of a claim against evidence. `model_id`, `prompt` and `usage` are None when the
    check of the values refused the claim, because then no model is asked."""

    kind: Literal["check"] = "check"
    purpose: Purpose  # "conflict": not supported is what confirms the conflict
    claim: str
    evidence: tuple[Evidence, ...]
    supported: bool | None
    reason: str | None
    model_id: str | None
    prompt: str | None
    usage: Usage | None


class ReviewSpan(_Span):
    """The review of one draft. It covers the checks of that draft, so its time contains theirs.
    `status` and `dropped_claims` are None if the response gives no answer."""

    kind: Literal["review"] = "review"
    problems: tuple[str, ...]
    status: Status | None
    dropped_claims: int | None


Span = Annotated[ModelSpan | ToolSpan | CheckSpan | ReviewSpan, Field(discriminator="kind")]


class Trace(_Strict):
    trace_id: str
    started_at: datetime  # UTC
    question: str
    version: str
    duration_ms: int
    error: str | None
    answer: Answer | None
    spans: tuple[Span, ...]
    messages: tuple[Message, ...]  # the whole conversation of the agent


class Measured(TypedDict):
    """The fields that every span has."""

    start_ms: int
    duration_ms: int
    error: str | None


def describe(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


class Recorder:
    """The spans of one question, and its clock."""

    def __init__(self) -> None:
        self.trace_id = uuid4().hex
        self._started_at = datetime.now(UTC)
        self._start = time.monotonic()
        self._spans: list[Span] = []

    def elapsed_ms(self) -> int:
        return int((time.monotonic() - self._start) * 1000)

    def measure[T](self, call: Callable[[], T], span: Callable[[Measured, T | None], Span]) -> T:
        """Makes the call and adds its span, also when the call raises. Then the span gets None as
        the result."""
        start = self.elapsed_ms()

        def add(result: T | None, error: str | None) -> None:
            duration = self.elapsed_ms() - start
            measured = Measured(start_ms=start, duration_ms=duration, error=error)
            self._spans.append(span(measured, result))

        try:
            result = call()
        except Exception as error:
            add(None, describe(error))
            raise
        add(result, None)
        return result

    def trace(
        self,
        question: str,
        version: str,
        messages: Sequence[Message],
        answer: Answer | None,
        error: str | None,
    ) -> Trace:
        return Trace(
            trace_id=self.trace_id,
            started_at=self._started_at,
            question=question,
            version=version,
            duration_ms=self.elapsed_ms(),
            error=error,
            answer=answer,
            spans=tuple(self._spans),
            messages=tuple(messages),
        )


def write_trace(trace: Trace, folder: Path) -> None:
    """Writes `<trace_id>.json`. Whatever goes wrong is only a warning: the answer is worth more."""
    try:
        # ASCII only: characters that nobody can see are visible in the file, and text of a
        # document cannot send control sequences to a terminal.
        content = trace.model_dump_json(indent=2, ensure_ascii=True) + "\n"
        folder = folder.expanduser()  # a `.env` file does not, and a folder named "~" is a trap
        folder.mkdir(parents=True, exist_ok=True)
        # A full disk leaves no cut file under the final name.
        unfinished = folder / f"{trace.trace_id}.tmp"
        unfinished.write_text(content, encoding="ascii")
        unfinished.replace(folder / f"{trace.trace_id}.json")
    except Exception as error:
        logging.getLogger(__name__).warning("the trace could not be written: %s", error)
