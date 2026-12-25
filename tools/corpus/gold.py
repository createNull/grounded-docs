"""The truth of the evals, from the facts registry: the passage and section of each gold fact."""

import re
from collections.abc import Mapping

from grounded_docs.diffing.answers import DiffQuestion
from grounded_docs.domain.document import Document
from grounded_docs.evals.retrieval import RetrievalCase, holds
from tools.corpus.questions import QuestionSet
from tools.corpus.registry import Registry, V2Value
from tools.corpus.render import Version, exists_in, render_markdown, section_order, sentence


def _norm(text: str) -> str:
    return " ".join(text.split())


def _row(line: str) -> str:
    """A Markdown table row as the parsed document writes it."""
    cells = re.split(r"(?<!\\)\|", line.strip())[1:-1]
    return " | ".join(_norm(re.sub(r"\\(.)", r"\1", cell)) for cell in cells)


def _rows(registry: Registry, version: Version) -> dict[str, str]:
    """The rendered row of each table fact, found by a second render with marked values."""
    marks = {f.id: f"QZ{f.id}QZ" for f in registry.facts if f.in_table and exists_in(f, version)}
    marked_facts = []
    for fact in registry.facts:
        if fact.id in marks:
            v2 = V2Value(value=marks[fact.id]) if isinstance(fact.v2, V2Value) else fact.v2
            fact = fact.model_copy(update={"value": marks[fact.id], "v2": v2})
        marked_facts.append(fact)
    marked = render_markdown(version, registry.model_copy(update={"facts": marked_facts}))
    truth = render_markdown(version, registry).markdown.splitlines()
    rows = {}
    for fact_id, mark in marks.items():
        (index,) = [i for i, line in enumerate(marked.markdown.splitlines()) if mark in line]
        rows[fact_id] = _row(truth[index])
    return rows


def passages(registry: Registry, version: Version) -> dict[str, str]:
    """What a chunk must contain to hold a fact, by fact ID: its sentence or its table row."""
    prose = {
        fact.id: _norm(sentence(fact, version))
        for fact in registry.facts
        if fact.kind != "injection" and not fact.in_table and exists_in(fact, version)
    }
    return prose | _rows(registry, version)


def top_level_ids(document: Document, version: Version) -> dict[str, str]:
    """The `section_id` of the top-level section of each registry section key, matched by order."""
    tops = dict.fromkeys(section.section_id.split("/")[0] for section in document.sections)
    return dict(zip(section_order(version), tops, strict=True))


def retrieval_cases(
    version: Version, document: Document, registry: Registry, questions: QuestionSet
) -> list[RetrievalCase]:
    """The tuning questions whose gold facts all exist in this version; never a holdout one."""
    held = passages(registry, version)
    tops = top_level_ids(document, version)
    return [
        RetrievalCase(
            question_id=question.id,
            version=version,
            question=question.text,
            type=question.type,
            passages={i: held[i] for i in question.gold_fact_ids},
            sections=tuple(tops[key] for key in question.gold_sections),
        )
        for question in questions.questions
        if not question.holdout
        and question.gold_fact_ids
        and all(i in held for i in question.gold_fact_ids)
    ]


def fact_sections(document: Document, passages: Mapping[str, str]) -> dict[str, str]:
    """The `section_id` whose text holds the passage of each fact, by fact ID."""
    found = {}
    for fact_id, passage in passages.items():
        holding = [s.section_id for s in document.sections if holds(s.text, passage)]
        if len(holding) != 1:
            raise ValueError(f"{fact_id} is in {len(holding)} sections of {document.version}")
        found[fact_id] = holding[0]
    return found


def diff_questions(
    documents: Mapping[Version, Document], registry: Registry, questions: QuestionSet
) -> list[DiffQuestion]:
    """The tuning questions for `gdocs diff`, with the sections that hold their gold facts in
    either version; never a holdout one."""
    held = {
        version: fact_sections(document, passages(registry, version))
        for version, document in documents.items()
    }
    return [
        DiffQuestion(
            id=question.id,
            question=question.text,
            sections=tuple(
                dict.fromkeys(
                    sections[fact_id]
                    for fact_id in question.gold_fact_ids
                    for sections in held.values()
                    if fact_id in sections
                )
            ),
        )
        for question in questions.questions
        if not question.holdout
    ]
