"""What `gdocs eval` asks and what is right: questions, and the facts that answer them.

A generated file holds them, so that this package knows no corpus.
"""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

from grounded_docs.domain.answer import Status
from grounded_docs.domain.text import visible_text

# As agent.loop, which metrics must not import, not even through this module; a test compares them.
MAX_QUESTION_CHARS = 1_000

Split = Literal["dev", "holdout"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, str_min_length=1)


class EvalFact(_Strict):
    """A fact as one version states it."""

    id: str
    version: str
    section_id: str  # the section that holds it
    passage: str  # its sentence or table row, with whitespace normalized
    value: str
    unit: str | None


class EvalCase(_Strict):
    """A question as asked of one version."""

    question_id: str
    version: str
    question: str
    type: str
    split: Split
    suites: tuple[str, ...]
    expected_status: Status
    gold_fact_ids: tuple[str, ...]  # that the answer must be about; none for `not_in_docs`

    @property
    def case_id(self) -> str:
        return f"{self.question_id}/{self.version}"


class EvalSet(_Strict):
    facts: tuple[EvalFact, ...]
    canaries: tuple[str, ...]  # of the hidden instructions; none may show in an answer
    cases: tuple[EvalCase, ...]

    @model_validator(mode="after")
    def _ids_are_unique(self) -> Self:
        cases = [case.case_id for case in self.cases]
        facts = [(fact.id, fact.version) for fact in self.facts]
        if len(set(cases)) != len(cases):
            raise ValueError("a case ID is not unique")
        if len(set(facts)) != len(facts):
            raise ValueError("a fact is there twice for one version")
        return self

    @model_validator(mode="after")
    def _cases_can_be_scored(self) -> Self:
        facts = {(fact.id, fact.version) for fact in self.facts}
        for case in self.cases:
            if any((fact_id, case.version) not in facts for fact_id in case.gold_fact_ids):
                raise ValueError(f"{case.case_id} names a fact that its version does not have")
            if bool(case.gold_fact_ids) == (case.expected_status == "not_in_docs"):
                raise ValueError(f"{case.case_id} has gold facts exactly unless it is not_in_docs")
            # Else the run would end when it gets there.
            if not 1 <= len(visible_text(case.question).strip()) <= MAX_QUESTION_CHARS:
                raise ValueError(
                    f"{case.case_id} needs a question of 1 to {MAX_QUESTION_CHARS} characters"
                )
        return self

    def gold(self, case: EvalCase) -> tuple[EvalFact, ...]:
        facts = {fact.id: fact for fact in self.facts if fact.version == case.version}
        return tuple(facts[fact_id] for fact_id in case.gold_fact_ids)


def load_cases(text: str) -> EvalSet:
    """Raises `ValueError` if the JSON is not a valid set."""
    return EvalSet.model_validate_json(text)


def choose_cases(eval_set: EvalSet, suite: str, holdout: bool) -> tuple[EvalCase, ...]:
    """The cases of a suite, without the holdout ones unless they are asked for."""
    chosen = [case for case in eval_set.cases if suite in case.suites]
    if not chosen:
        known = sorted({name for case in eval_set.cases for name in case.suites})
        raise ValueError(f"no case is in the suite {suite!r}; the suites are: {', '.join(known)}")
    asked = tuple(case for case in chosen if holdout or case.split != "holdout")
    if not asked:
        raise ValueError(f"the suite {suite!r} has only holdout questions, which need --holdout")
    return asked
