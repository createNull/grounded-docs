"""One question, answered in two phases: the model searches with tools, then it writes the answer
as JSON in a request without tools. With a validator, each claim of that answer is checked against
the text that it cites.

The caps below keep a run finite, also when an injection asks for more, and keep its prompts
inside the context of the model.
"""

import json
import time
from collections.abc import Sequence
from functools import partial
from typing import Protocol
from uuid import uuid4

from pydantic import JsonValue

from grounded_docs.agent.draft import Checked, Review, after_repair, check_draft, draft_schema
from grounded_docs.agent.prompts import Prompts, load_prompts
from grounded_docs.agent.tools import MAX_QUERY_CHARS, TOOLS, ToolResult
from grounded_docs.domain.answer import Answer, Validation
from grounded_docs.domain.document import Section
from grounded_docs.domain.text import visible_text
from grounded_docs.domain.usage import Usage
from grounded_docs.llm.base import LLMRequest, LLMResponse, Message, ProviderError, ToolCall
from grounded_docs.llm.budget import BudgetGuard
from grounded_docs.validate.entailment import Validator
from grounded_docs.validate.evidence import Evidence
from grounded_docs.validate.values import has_unknown_value

PROMPT_VERSION = "v2"
MAX_STEPS = 6  # model calls of the search
MAX_TOOL_CALLS = 8  # of a whole run; the search that the loop makes itself may come on top
STEP_TOKENS = 600
ANSWER_TOKENS = 1_000
# The size that the conversation may reach in the search. The rest of the context is for the
# answer and one repair.
SEARCH_TOKENS = 4_400
MAX_QUESTION_CHARS = 1_000

_NO_MORE_CALLS = "No more tool calls are possible. Answer from the results above."
_NO_ROOM = "No room is left for this result. Answer from the results above."
_UNKNOWN_VALUE = "it has a number, date, version or unit that its quotes do not have."
_UNSUPPORTED = (
    "its quotes do not say all of this. Say only what they say, or cite a passage that does."
)


class AnswerError(Exception):
    """The model gave no usable answer, also after one repair."""


class VersionError(Exception):
    """The asked version is not stored or has no search index."""


class QuestionError(ValueError):
    """The question is blank or too long."""


class Documents(Protocol):
    def run(self, call: ToolCall) -> ToolResult: ...

    def section(self, version: str, section_id: str) -> Section | None: ...


def _tokens(text: str) -> int:
    """An estimate, rounded up: English tool results take 4.1 to 4.4 bytes for a token of both
    agent models. The next response replaces it by the actual count."""
    return -(-len(text.encode("utf-8")) // 4)


class _Run:
    """The conversation of one question, and what it has cost."""

    def __init__(
        self,
        version: str,
        provider: BudgetGuard,
        documents: Documents,
        validator: Validator | None,
        messages: list[Message],
    ) -> None:
        self.version = version
        self.provider = provider
        self.documents = documents
        self.validator = validator
        self.messages = messages
        self.input_tokens = 0
        self.output_tokens = 0
        self._size = sum(_tokens(message.content) for message in messages)
        self._calls = 0
        self._found = False  # a tool call has read the asked version
        self._fell_back = False
        self._refusal: str | None = None  # set when no more calls are run

    def _count(self, usage: Usage) -> None:
        self.input_tokens += usage.input_tokens
        self.output_tokens += usage.output_tokens

    def _ask(self, request: LLMRequest) -> LLMResponse:
        response = self.provider.generate(request)
        usage = response.usage
        self._count(usage)
        self._size = usage.input_tokens + usage.output_tokens
        return response

    def _reads_the_version(self, call: ToolCall) -> bool:
        version = call.arguments.get("version")
        return isinstance(version, str) and visible_text(version) == self.version

    def _call(self, call: ToolCall) -> ToolResult:
        self._calls += 1
        result = self.documents.run(call)
        # Else an outage would look like "not in the docs".
        if result.error in ("unknown_version", "not_indexed") and self._reads_the_version(call):
            raise VersionError(f"version {self.version!r} cannot be searched: {result.error}")
        return result

    def _append_result(self, call: ToolCall, content: str) -> None:
        self.messages.append(Message(role="tool", content=content, tool_name=call.name))

    def _keep(self, call: ToolCall) -> None:
        """Runs the call and keeps its result if there is room. The first success always stays."""
        result = self._call(call)
        size = _tokens(result.content)
        success = result.error is None and self._reads_the_version(call)
        if self._size + size > SEARCH_TOKENS and (self._found or not success):
            self._refusal = _NO_ROOM
            self._append_result(call, _NO_ROOM)
            return
        self._found = self._found or success
        self._size += size
        self._append_result(call, result.content)

    def _run_calls(self, message: Message) -> None:
        self.messages.append(message)
        for call in message.tool_calls:
            if self._refusal is None and self._calls >= MAX_TOOL_CALLS:
                self._refusal = _NO_MORE_CALLS
            if self._refusal is None:
                self._keep(call)
            else:
                # Ollama links results to calls only by order, so each call gets one.
                self._append_result(call, self._refusal)

    def _fall_back(self, question: str) -> None:
        """A search of our own, for a model that did not make one."""
        self._fell_back = True
        arguments = {"query": question[:MAX_QUERY_CHARS], "version": self.version}
        call = ToolCall(name="search_docs", arguments=dict(arguments))
        self.messages.append(Message(role="assistant", content="", tool_calls=(call,)))
        self._keep(call)

    def _step(self, question: str) -> bool:
        """One model call of the search. False ends the search."""
        request = LLMRequest(messages=tuple(self.messages), max_tokens=STEP_TOKENS, tools=TOOLS)
        try:
            response = self._ask(request)
        except ProviderError:
            # Ollama fails on a tool call that it cannot read, and at temperature 0 the same
            # request would fail again.
            response = None
        if response is not None and response.message.tool_calls:
            self._run_calls(response.message)
        elif self._found:
            if response is not None:
                self.messages.append(response.message)
            return False
        elif self._fell_back:
            return False
        else:
            # Its text is left out: it can be a tool call that was written as text.
            self._fall_back(question)
        return self._refusal is None and self._size <= SEARCH_TOKENS

    def search(self, question: str) -> None:
        for _ in range(MAX_STEPS):
            if not self._step(question):
                break
        if not self._found and not self._fell_back:
            self._fall_back(question)

    def _check_claim(
        self, validator: Validator, question: str, claim: str, evidence: Sequence[Evidence]
    ) -> str | None:
        if has_unknown_value(claim, evidence, question):
            return _UNKNOWN_VALUE
        verdict, usage = validator.judge(claim, evidence)
        self._count(usage)  # not into _size: it is no part of the agent's conversation
        return None if verdict.supported else _UNSUPPORTED

    def answer(self, question: str, prompts: Prompts) -> Checked:
        schema = draft_schema()
        text = prompts.answer.format(question=question, schema=json.dumps(schema))
        self.messages.append(Message(role="user", content=text))
        response, review = self._draft(schema, question)
        checked = review.checked
        if review.problems:
            repair = prompts.repair.format(problems="\n".join(review.problems))
            # Only its text: a tool call would need a result.
            said = Message(role="assistant", content=response.message.content)
            self.messages += [said, Message(role="user", content=repair)]
            _, review = self._draft(schema, question)
            checked = after_repair(checked, review.checked)
        if checked is None:
            raise AnswerError("no usable answer after one repair: " + " ".join(review.problems))
        return checked

    def _draft(self, schema: dict[str, JsonValue], question: str) -> tuple[LLMResponse, Review]:
        request = LLMRequest(
            messages=tuple(self.messages), max_tokens=ANSWER_TOKENS, output_schema=schema
        )
        response = self._ask(request)

        def load(section_id: str) -> Section | None:
            return self.documents.section(self.version, section_id)

        validator = self.validator
        check = None if validator is None else partial(self._check_claim, validator, question)
        return response, check_draft(response, self.version, load, check)


def answer_question(
    question: str,
    version: str,
    *,
    provider: BudgetGuard,
    documents: Documents,
    validator: Validator | None,
) -> Answer:
    """The answer from one documentation version; `validator` is None when it is off. Raises
    `AnswerError`, `VersionError`, `ProviderError`, `BudgetExceededError` or `QuestionError`
    (a blank or too long question)."""
    started = time.monotonic()
    question = visible_text(question).strip()
    if not 1 <= len(question) <= MAX_QUESTION_CHARS:
        raise QuestionError(f"a question needs 1 to {MAX_QUESTION_CHARS} characters")
    version = visible_text(version)  # as the tools read it
    prompts = load_prompts(PROMPT_VERSION)
    messages = [
        Message(role="system", content=prompts.system),
        Message(role="user", content=prompts.question.format(version=version, question=question)),
    ]
    run = _Run(version, provider, documents, validator, messages)
    run.search(question)
    checked = run.answer(question, prompts)
    usage = Usage(
        input_tokens=run.input_tokens,
        output_tokens=run.output_tokens,
        latency_ms=int((time.monotonic() - started) * 1000),
    )
    validation = None
    if validator is not None:
        validation = Validation(
            model_id=validator.model_id,
            prompt=validator.prompt_name,
            dropped_claims=checked.dropped_claims,
        )
    return Answer(
        status=checked.status,
        answer_text=checked.answer_text,
        claims=checked.claims,
        conflict=checked.conflict,
        validation=validation,
        prompt_version=PROMPT_VERSION,
        model_id=provider.model_id,
        usage=usage,
        trace_id=uuid4().hex,
    )
