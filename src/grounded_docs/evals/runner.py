"""Asks the cases of an eval and makes a record of each answer."""

import time
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict

from grounded_docs.agent.loop import AnswerError
from grounded_docs.domain.answer import Answer
from grounded_docs.domain.document import Chunk
from grounded_docs.domain.text import visible_text
from grounded_docs.evals.cases import EvalCase, EvalFact, EvalSet
from grounded_docs.evals.metrics import score, unsupported
from grounded_docs.evals.results import SCHEMA, Artifacts, EvalRecord, Expected
from grounded_docs.llm.base import ProviderError
from grounded_docs.llm.budget import BudgetExceededError

# In a row. Then the model runtime is down, and everything after it would be worthless.
MAX_PROVIDER_ERRORS = 3

OnFound = Callable[[Sequence[Chunk]], None]
Ask = Callable[[str, str, OnFound], Answer]  # (question, version, on_found)


class RunSettings(BaseModel):
    """What the records of one run share."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    run_id: str
    git_sha: str | None
    suite: str
    variant: str
    model: str
    prompt_version: str
    validator: str  # "<model> (<prompt file>)" or "off"
    chunker: str
    retrieval: str


def _value(fact: EvalFact) -> str:
    return fact.value if fact.unit is None else f"{fact.value} {fact.unit}"


def _artifacts(
    case: EvalCase, eval_set: EvalSet, answer: Answer | None, error: str | None
) -> Artifacts:
    validation = None if answer is None else answer.validation
    return Artifacts(
        question=case.question,
        expected=Expected(
            status=case.expected_status, values=tuple(map(_value, eval_set.gold(case)))
        ),
        status=None if answer is None else answer.status,
        answer_text=None if answer is None else answer.answer_text,
        claims=() if answer is None else answer.claims,
        conflict=None if answer is None else answer.conflict,
        dropped_claims=None if validation is None else validation.dropped_claims,
        unsupported=() if answer is None else tuple(unsupported(case, eval_set, answer)),
        trace_id=None if answer is None else answer.trace_id,
        error=error,
    )


def run_cases(
    eval_set: EvalSet,
    cases: Sequence[EvalCase],
    ask: Ask,
    *,
    trials: int,
    settings: RunSettings,
    clock: Callable[[], float] = time.monotonic,
) -> Iterator[EvalRecord]:
    """One record for each case of each trial, as soon as it exists. A question without an answer
    gives a failed record; `VersionError` and a third `ProviderError` in a row go up."""
    provider_errors = 0
    for trial in range(trials):
        for case in cases:
            searches: list[Sequence[Chunk]] = []
            answer: Answer | None = None
            error: str | None = None
            down: ProviderError | None = None
            started_at = datetime.now(UTC)
            start = clock()
            try:
                answer = ask(case.question, case.version, searches.append)
                provider_errors = 0
            except (AnswerError, BudgetExceededError) as failure:
                error = visible_text(str(failure))
                provider_errors = 0
            except ProviderError as failure:
                error = visible_text(str(failure))
                provider_errors += 1
                if provider_errors == MAX_PROVIDER_ERRORS:
                    down = failure
            latency_ms = int((clock() - start) * 1000)
            yield EvalRecord(
                schema=SCHEMA,
                run_id=settings.run_id,
                git_sha=settings.git_sha,
                suite=settings.suite,
                variant=settings.variant,
                case_id=case.case_id,
                trial=trial,
                planned_records=trials * len(cases),
                started_at=started_at,
                metrics=score(case, eval_set, answer, searches, latency_ms),
                tags={
                    "type": case.type,
                    "version": case.version,
                    "split": case.split,
                    "model": settings.model,
                    "prompt_version": settings.prompt_version,
                    "validator": settings.validator,
                    "chunker": settings.chunker,
                    "retrieval": settings.retrieval,
                },
                artifacts=_artifacts(case, eval_set, answer, error),
            )
            if down is not None:
                raise down
