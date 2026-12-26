"""Which answers differ between two versions of a documentation set.

The questions about changed sections are answered from both versions, with some others as a
control. The answers are compared by the passages that they cite and without a model
(docs/adr/0005-changed-answers.md).
"""

import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter

from grounded_docs.agent.loop import MAX_QUESTION_CHARS, AnswerError
from grounded_docs.diffing.passages import Passage, are_the_same, passages_of, stand_in
from grounded_docs.diffing.sections import SectionChange
from grounded_docs.domain.answer import Answer, Citation
from grounded_docs.domain.document import Document
from grounded_docs.domain.text import visible_text
from grounded_docs.llm.budget import BudgetExceededError

Group = Literal["affected", "control"]
Outcome = Literal["changed", "unchanged", "unstable", "failed"]
Ask = Callable[[str, str], Answer]  # (question, version)


class DocumentsChangedError(Exception):
    """A citation is not in the document that it was made from."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, str_min_length=1)


class DiffQuestion(_Strict):
    id: str
    question: str
    sections: tuple[str, ...]  # that hold the answer, in either version; may be empty


class AnswerDiff(_Strict):
    question: DiffQuestion
    group: Group
    outcome: Outcome
    versions: tuple[str, str]  # the old and the new one
    old: Answer | None  # None: no answer, see `error`
    new: Answer | None
    gone: tuple[Citation, ...]  # citations of `old` whose passage is not in the new version
    added: tuple[Citation, ...]  # citations of `new` whose passage is not in the old version
    error: str | None


_QUESTIONS = TypeAdapter(tuple[DiffQuestion, ...])


def load_questions(text: str) -> tuple[DiffQuestion, ...]:
    """The questions of a JSON list. Raises `ValueError` if it is not valid."""
    questions = _QUESTIONS.validate_json(text)
    seen: set[str] = set()
    for question in questions:
        if question.id in seen:
            raise ValueError(f"question ID {question.id} is not unique")
        # Else the run would end when it gets there.
        if not 1 <= len(visible_text(question.question).strip()) <= MAX_QUESTION_CHARS:
            raise ValueError(f"question {question.id} needs 1 to {MAX_QUESTION_CHARS} characters")
        seen.add(question.id)
    return questions


def _under(section_id: str, top: str) -> bool:
    return section_id == top or section_id.startswith(f"{top}/")


def choose(
    questions: Sequence[DiffQuestion],
    old: Document,
    new: Document,
    changes: Sequence[SectionChange],
    control: int,
) -> tuple[tuple[DiffQuestion, Group], ...]:
    """The questions about a section that differs, and `control` of the others, in their order.
    Raises `ValueError` for a section that is in neither version: its question would silently
    never be asked."""
    known = {section.section_id for section in (*old.sections, *new.sections)}
    for question in questions:
        for section_id in question.sections:
            if section_id not in known:
                raise ValueError(
                    f"question {question.id} names section {section_id}, which is in neither"
                    " version"
                )
    affected = {
        question.id
        for question in questions
        if any(_under(c.section_id, named) for c in changes for named in question.sections)
    }
    # By the hash of the ID: a stable sample that looks random and needs no generator.
    others = sorted(
        (question.id for question in questions if question.id not in affected),
        key=lambda i: hashlib.sha256(i.encode("utf-8")).hexdigest(),
    )
    sampled = set(others[:control])
    return tuple(
        (question, "affected" if question.id in affected else "control")
        for question in questions
        if question.id in affected | sampled
    )


_Cited = Mapping[Citation, tuple[Passage, ...]]


def _cited(answer: Answer, own: Document) -> _Cited:
    """The citations of an answer, with the passages that they stand for."""
    sections = {section.section_id: section for section in own.sections}
    cited: dict[Citation, tuple[Passage, ...]] = {}
    for citation in (c for claim in answer.claims for c in claim.citations):
        section = sections.get(citation.section_id)
        passages = None if section is None else passages_of(section, citation.quote)
        if passages is None:
            raise DocumentsChangedError(
                f"the quote of a citation is not in section {citation.section_id} of"
                f" {citation.doc_version}: the stored documentation changed during the run"
            )
        cited[citation] = passages
    return cited


def _missing(cited: _Cited, own: Document, other: Document) -> tuple[Citation, ...]:
    """The citations of an answer from `own` that do not stand in `other`."""
    mine = {section.section_id: section for section in own.sections}
    theirs = {section.section_id: section for section in other.sections}
    return tuple(
        citation
        for citation, passages in cited.items()
        if not stand_in(passages, mine[citation.section_id], theirs.get(citation.section_id))
    )


def _basis(cited: _Cited) -> set[Passage]:
    return {passage for passages in cited.values() for passage in passages}


def _compare(
    question: DiffQuestion,
    group: Group,
    old: tuple[Document, Answer],
    new: tuple[Document, Answer],
) -> AnswerDiff:
    (old_document, before), (new_document, after) = old, new
    cited_before, cited_after = _cited(before, old_document), _cited(after, new_document)
    gone = _missing(cited_before, old_document, new_document)
    added = _missing(cited_after, new_document, old_document)
    outcome: Outcome = "unchanged"
    if gone or added:
        outcome = "changed"
    elif before.status != after.status or not are_the_same(
        _basis(cited_before), _basis(cited_after)
    ):
        outcome = "unstable"
    return AnswerDiff(
        question=question,
        group=group,
        outcome=outcome,
        versions=(old_document.version, new_document.version),
        old=before,
        new=after,
        gone=gone,
        added=added,
        error=None,
    )


def _diff(
    question: DiffQuestion, group: Group, old: Document, new: Document, ask: Ask
) -> AnswerDiff:
    answers: list[Answer] = []
    for document in (old, new):
        try:
            answers.append(ask(question.question, document.version))
        except (AnswerError, BudgetExceededError) as error:
            return AnswerDiff(
                question=question,
                group=group,
                outcome="failed",
                versions=(old.version, new.version),
                old=answers[0] if answers else None,
                new=None,
                gone=(),
                added=(),
                error=f"{document.version}: {error}",
            )
    return _compare(question, group, (old, answers[0]), (new, answers[1]))


def diff_answers(
    chosen: Sequence[tuple[DiffQuestion, Group]], old: Document, new: Document, ask: Ask
) -> Iterator[AnswerDiff]:
    """One result for each question, as soon as it exists. A question without an answer has the
    outcome `failed`; other errors than that go up."""
    for question, group in chosen:
        yield _diff(question, group, old, new, ask)
