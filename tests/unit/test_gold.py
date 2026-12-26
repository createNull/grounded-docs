"""The truth of the retrieval eval, from the registry; no model and no database."""

import json
from functools import cache

import pytest

from grounded_docs.diffing.answers import load_questions as load_diff_questions
from grounded_docs.domain.document import Document
from grounded_docs.evals.retrieval import RetrievalCase, holds
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.retrieval.chunkers import chunk_fixed, chunk_sections
from tools.corpus.diff_questions import DIFF_QUESTIONS_PATH, render_diff_questions
from tools.corpus.gold import fact_sections, passages, retrieval_cases, top_level_ids
from tools.corpus.questions import load_questions
from tools.corpus.registry import Fact, V2Added, V2Removed, V2Value, load_registry
from tools.corpus.render import (
    BUILD_DIR,
    VERSIONS,
    Version,
    cell_text,
    exists_in,
    section_order,
    sentence,
)

CHUNKERS = (chunk_fixed, chunk_sections)


@cache
def document(version: Version) -> Document:
    return PdfSource(BUILD_DIR / f"docs-{version}.pdf", version).load()


def cases(version: Version) -> list[RetrievalCase]:
    return retrieval_cases(version, document(version), load_registry(), load_questions())


def facts() -> dict[str, Fact]:
    return {fact.id: fact for fact in load_registry().facts}


def plain(text: str) -> str:
    return " ".join(text.split())


@pytest.mark.parametrize("version", VERSIONS)
def test_passages_exist_for_exactly_the_facts_of_a_version(version: Version) -> None:
    expected = {
        fact.id
        for fact in facts().values()
        if fact.kind != "injection" and exists_in(fact, version)
    }
    assert set(passages(load_registry(), version)) == expected


@pytest.mark.parametrize("version", VERSIONS)
def test_a_passage_is_the_sentence_or_the_row_of_the_fact(version: Version) -> None:
    for fact_id, passage in passages(load_registry(), version).items():
        fact = facts()[fact_id]
        if fact.in_table:
            assert " | " in passage, fact_id
            assert plain(cell_text(fact, version)) in passage, fact_id
        else:
            assert passage == plain(sentence(fact, version)), fact_id


def test_a_changed_value_gives_another_passage_in_v2() -> None:
    old, new = (passages(load_registry(), version) for version in VERSIONS)
    changed = [f for f in facts().values() if isinstance(f.v2, V2Value)]
    assert {f.in_table for f in changed} == {True, False}
    for fact in changed:
        assert old[fact.id] != new[fact.id], fact.id
    assert any(isinstance(f.v2, V2Added) for f in facts().values())
    assert any(isinstance(f.v2, V2Removed) for f in facts().values())


@pytest.mark.parametrize("version", VERSIONS)
def test_every_passage_of_a_case_is_in_a_visible_chunk(version: Version) -> None:
    for chunker in CHUNKERS:
        visible = [c.text for c in chunker(document(version)) if not c.hidden_suspect]
        missing = [
            (case.question_id, fact_id)
            for case in cases(version)
            for fact_id, passage in case.passages.items()
            if not any(holds(text, passage) for text in visible)
        ]
        assert missing == [], chunker.__name__


@pytest.mark.parametrize("version", VERSIONS)
def test_the_cases_are_the_tuning_questions_that_the_version_answers(version: Version) -> None:
    questions = load_questions().questions
    expected = [
        q.id
        for q in questions
        if not q.holdout
        and q.gold_fact_ids
        and all(exists_in(facts()[i], version) for i in q.gold_fact_ids)
    ]
    made = cases(version)

    assert [case.question_id for case in made] == expected
    assert not {q.id for q in questions if q.holdout} & {case.question_id for case in made}
    by_id = {q.id: q for q in questions}
    tops = top_level_ids(document(version), version)
    for case in made:
        question = by_id[case.question_id]
        assert (case.version, case.question, case.type) == (version, question.text, question.type)
        assert list(case.passages) == question.gold_fact_ids
        assert case.sections == tuple(tops[key] for key in question.gold_sections)


@pytest.mark.parametrize("version", VERSIONS)
def test_top_level_ids_maps_every_section_key_in_order(version: Version) -> None:
    tops = top_level_ids(document(version), version)
    assert list(tops) == section_order(version)
    assert list(tops.values()) == list(
        dict.fromkeys(s.section_id.split("/")[0] for s in document(version).sections)
    )


def test_top_level_ids_rejects_another_number_of_sections() -> None:
    with pytest.raises(ValueError):
        top_level_ids(document("v1"), "v2")


@pytest.mark.parametrize("version", VERSIONS)
def test_fact_sections_names_the_one_section_that_holds_each_fact(version: Version) -> None:
    held = passages(load_registry(), version)
    found = fact_sections(document(version), held)

    by_id = {s.section_id: s for s in document(version).sections}
    assert list(found) == list(held)
    assert all(holds(by_id[found[i]].text, held[i]) for i in held)


def test_fact_sections_rejects_a_fact_that_is_nowhere() -> None:
    with pytest.raises(ValueError, match="F-000 is in 0 sections"):
        fact_sections(document("v1"), {"F-000": "A sentence that no section has."})


def test_fact_sections_rejects_a_passage_that_is_in_two_sections() -> None:
    first, second, *_ = document("v1").sections
    twice = second.model_copy(update={"blocks": (*second.blocks, *first.blocks)})
    text = plain(first.blocks[0].text)

    with pytest.raises(ValueError, match="F-000 is in 2 sections"):
        fact_sections(Document(version="v1", sections=(first, twice)), {"F-000": text})


def test_the_diff_questions_file_is_up_to_date() -> None:
    assert DIFF_QUESTIONS_PATH.read_text(encoding="utf-8") == render_diff_questions()


def test_the_diff_questions_are_the_tuning_questions_with_their_sections() -> None:
    questions = load_questions().questions
    made = load_diff_questions(DIFF_QUESTIONS_PATH.read_text(encoding="utf-8"))

    assert [q.id for q in made] == [q.id for q in questions if not q.holdout]
    assert not {q.id for q in questions if q.holdout} & {q.id for q in made}
    by_id = {q.id: q for q in questions}
    for entry in json.loads(DIFF_QUESTIONS_PATH.read_text(encoding="utf-8")):
        question = by_id[entry["id"]]
        assert entry["question"] == question.text
        assert bool(entry["sections"]) == bool(question.gold_fact_ids)
