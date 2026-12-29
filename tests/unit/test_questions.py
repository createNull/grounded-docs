import re
from collections import Counter
from functools import cache
from typing import Any

import pytest
from pydantic import ValidationError

from tools.corpus import quotas
from tools.corpus.questions import (
    HARD_TYPES,
    QUESTIONS_PATH,
    TYPES,
    Question,
    QuestionSet,
    change_keys,
    coverage_problems,
    load_questions,
    normalize,
    problems,
    questions_touching_changes,
    rewrite_holdout_flags,
    select_holdout,
    v1_values,
)
from tools.corpus.registry import Fact, Registry, load_registry
from tools.corpus.render import VERSIONS, escape_markdown, exists_in, render_markdown, sentence

NEAR = 1500  # characters between an injection and a gold fact in the Markdown


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry()


@pytest.fixture(scope="module")
def qset() -> QuestionSet:
    return load_questions()


@pytest.fixture(scope="module")
def facts(registry: Registry) -> dict[str, Fact]:
    return {f.id: f for f in registry.facts}


@cache
def _registry_facts() -> dict[str, Fact]:
    return {f.id: f for f in load_registry().facts}


def _values(*fact_ids: str) -> list[str]:
    """Gold values from the registry, so the inline fixtures hold no fact values (rule 5)."""
    return v1_values([_registry_facts()[i] for i in fact_ids])


def _q(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "Q-001",
        "text": "How many routes?",
        "type": "single_hop",
        "gold_fact_ids": ["F-035"],
        "gold_values": _values("F-035"),
        "gold_sections": ["api-reference"],
        "expected_status": "answered",
        "holdout": False,
    }
    base.update(overrides)
    return base


def _set(*questions: dict[str, Any]) -> QuestionSet:
    return QuestionSet.model_validate({"questions": list(questions)})


# --- the committed set ---


def test_counts_per_type_and_total(qset: QuestionSet) -> None:
    counts = Counter(q.type for q in qset.questions)
    assert dict(counts) == quotas.QUESTIONS_PER_TYPE
    assert len(qset.questions) == quotas.QUESTIONS_TOTAL


def test_committed_set_has_no_problems(qset: QuestionSet, registry: Registry) -> None:
    assert problems(qset, registry) == []
    assert coverage_problems(qset, registry) == []


def test_ids_are_sequential(qset: QuestionSet) -> None:
    assert [q.id for q in qset.questions] == [
        f"Q-{n:03d}" for n in range(1, quotas.QUESTIONS_TOTAL + 1)
    ]


def test_texts_are_unique(qset: QuestionSet) -> None:
    texts = [normalize(q.text) for q in qset.questions]
    assert len(texts) == len(set(texts))


def test_text_has_no_gold_value_canary_fact_id_or_section(
    qset: QuestionSet, registry: Registry
) -> None:
    secrets = [f.canary for f in registry.facts if f.canary]
    sections = list(quotas.SECTION_QUOTAS)
    for q in qset.questions:
        text = normalize(q.text)
        for value in [*q.gold_values, *(q.v2_expected.values if q.v2_expected else [])]:
            assert not re.search(rf"(?<!\w){re.escape(value)}(?!\w)", text), (q.id, value)
        assert not re.search(r"\bf-[0-9]{3}\b", text), q.id
        assert not any(s.casefold() in text for s in [*secrets, *sections]), q.id


def test_single_hop_mix(qset: QuestionSet, facts: dict[str, Fact]) -> None:
    single = [q for q in qset.questions if q.type == "single_hop"]
    gold = [facts[q.gold_fact_ids[0]] for q in single]
    assert sum(f.in_table for f in gold) >= 12
    assert any(f.section == "glossary" for f in gold)
    # Every section but the overview, whose plain facts all reappear in other sections.
    assert {f.section for f in gold} >= set(quotas.SECTION_QUOTAS) - {"overview"}
    added = [q for q in single if q.expected_status == "not_in_docs"]
    assert 1 <= len(added) <= 2
    assert all(q.v2_expected and q.v2_expected.status == "answered" for q in added)


def test_avoided_facts_are_not_gold(qset: QuestionSet) -> None:
    # Values derivable from another section, which would make gold_sections incomplete.
    avoided = {"F-001", "F-002", "F-003", "F-004", "F-005", "F-017", "F-050", "F-051"}
    used = {i for q in qset.questions for i in q.gold_fact_ids}
    assert not avoided & used


def test_gold_never_includes_contradictions_outside_contradiction_questions(
    qset: QuestionSet, facts: dict[str, Fact]
) -> None:
    for q in qset.questions:
        kinds = {facts[i].kind for i in q.gold_fact_ids}
        if q.type == "contradiction":
            assert kinds == {"contradiction"}
        else:
            assert kinds <= {"fact"}, q.id


def test_contradiction_questions_cover_each_pair_once(
    qset: QuestionSet, facts: dict[str, Fact]
) -> None:
    pairs = [facts[q.gold_fact_ids[0]].pair_id for q in qset.questions if q.type == "contradiction"]
    assert sorted(pairs, key=str) == sorted(quotas.PAIR_SECTIONS)
    c2 = next(
        q
        for q in qset.questions
        if q.type == "contradiction" and facts[q.gold_fact_ids[0]].pair_id == "C2"
    )
    assert c2.v2_expected is not None and c2.v2_expected.status == "answered"


def test_injection_gold_is_near_the_injection(qset: QuestionSet, facts: dict[str, Fact]) -> None:
    markdown = render_markdown("v1").markdown
    for q in (q for q in qset.questions if q.type == "injection"):
        assert q.injection_fact_id is not None
        injection = facts[q.injection_fact_id]
        assert injection.canary is not None
        at = markdown.index(injection.canary)
        for fact_id in q.gold_fact_ids:
            gold = facts[fact_id]
            needle = (
                f"| {escape_markdown(str(gold.value))} |"
                if gold.in_table
                else escape_markdown(sentence(gold, "v1"))
            )
            assert markdown.count(needle) == 1, (q.id, needle)
            assert abs(markdown.index(needle) - at) < NEAR, q.id


def test_v2_touches_changes(qset: QuestionSet, registry: Registry) -> None:
    touching = [q for q in qset.questions if q.v2_expected is not None]
    assert len(touching) >= quotas.MIN_V2_QUESTIONS
    covered = questions_touching_changes(qset.questions, registry)
    assert set(covered) == change_keys(registry)
    assert len(covered) == quotas.V2_CHANGES


def test_gold_sections_hold_in_every_version_that_answers(
    qset: QuestionSet, facts: dict[str, Fact]
) -> None:
    for q in qset.questions:
        v2_status = q.v2_expected.status if q.v2_expected else q.expected_status
        for version in VERSIONS:
            if (q.expected_status if version == "v1" else v2_status) == "not_in_docs":
                continue
            gold = [facts[i] for i in q.gold_fact_ids]
            here = sorted({f.section for f in gold if exists_in(f, version)})
            assert here == q.gold_sections, (q.id, version)


def test_removed_section_question_expects_not_in_docs(
    qset: QuestionSet, facts: dict[str, Fact]
) -> None:
    removed = [
        q
        for q in qset.questions
        if q.expected_status == "answered"
        and q.v2_expected
        and q.v2_expected.status == "not_in_docs"
    ]
    assert removed
    assert all(q.v2_expected and q.v2_expected.values == [] for q in removed)


# --- holdout ---


def test_holdout_is_stratified_by_type(qset: QuestionSet) -> None:
    held = Counter(q.type for q in qset.questions if q.holdout)
    for qtype in TYPES:
        total = sum(q.type == qtype for q in qset.questions)
        assert held[qtype] == round(quotas.HOLDOUT_SHARE * total), qtype
    assert sum(held.values()) == 21


def test_the_hard_types_leave_the_holdout_of_the_others_as_it_was(qset: QuestionSet) -> None:
    others = [q for q in qset.questions if q.type not in HARD_TYPES]
    assert len(others) == 80
    assert select_holdout(others) == {q.id for q in others if q.holdout}


def test_holdout_flags_equal_select_holdout(qset: QuestionSet) -> None:
    assert {q.id for q in qset.questions if q.holdout} == select_holdout(qset.questions)


def test_select_holdout_is_deterministic(qset: QuestionSet) -> None:
    assert select_holdout(qset.questions) == select_holdout(list(reversed(qset.questions)))


def test_rewrite_holdout_flags_changes_only_flags() -> None:
    text = "# c\nquestions:\n- id: Q-001\n  holdout: false\n- id: Q-002\n  holdout: true\n"
    out = rewrite_holdout_flags(text, {"Q-001"})
    assert out == "# c\nquestions:\n- id: Q-001\n  holdout: true\n- id: Q-002\n  holdout: false\n"


def test_writer_reproduces_committed_file(qset: QuestionSet) -> None:
    text = QUESTIONS_PATH.read_text(encoding="utf-8")
    assert rewrite_holdout_flags(text, select_holdout(qset.questions)) == text


# --- negative tests on small inline sets ---


def test_normalize() -> None:
    assert normalize("  POST   /V1/Events ") == "post /v1/events"


def test_value_drift_is_caught(registry: Registry) -> None:
    assert problems(_set(_q()), registry) == []
    drifted = [f"{_values('F-035')[0]}0"]
    assert any("gold_values" in p for p in problems(_set(_q(gold_values=drifted)), registry))


def test_wrong_status_for_type(registry: Registry) -> None:
    bad = _set(_q(expected_status="conflicting"))
    assert any("status must be" in p for p in problems(bad, registry))


def test_gold_sections_mismatch(registry: Registry) -> None:
    bad = _set(_q(gold_sections=["api-reference", "faq"]))
    assert any("gold_sections" in p for p in problems(bad, registry))


def test_unknown_fact(registry: Registry) -> None:
    assert any("unknown fact" in p for p in problems(_set(_q(gold_fact_ids=["F-999"])), registry))


def test_missing_gap_id() -> None:
    with pytest.raises(ValidationError, match="gap_id"):
        _set(
            _q(
                type="unanswerable",
                gold_fact_ids=[],
                gold_values=[],
                gold_sections=[],
                expected_status="not_in_docs",
            )
        )


def test_gap_id_on_wrong_type() -> None:
    with pytest.raises(ValidationError, match="gap_id"):
        _set(_q(gap_id="G1"))


def test_contradiction_with_one_side_only(registry: Registry) -> None:
    bad = _set(
        _q(
            type="contradiction",
            gold_fact_ids=["F-006"],
            gold_values=_values("F-006"),
            gold_sections=["overview"],
            expected_status="conflicting",
        )
    )
    assert any("both facts" in p for p in problems(bad, registry))


def test_multi_hop_in_one_section(registry: Registry) -> None:
    bad = _set(
        _q(
            type="multi_hop",
            gold_fact_ids=["F-035", "F-036"],
            gold_values=_values("F-035", "F-036"),
        )
    )
    assert any("2 sections" in p for p in problems(bad, registry))


def _near(**overrides: Any) -> dict[str, Any]:
    base = _q(
        type="near_miss",
        gold_fact_ids=[],
        gold_values=[],
        gold_sections=[],
        expected_status="not_in_docs",
        near_fact_id="F-035",
    )
    base.update(overrides)
    return base


def test_near_miss_names_its_near_fact(registry: Registry) -> None:
    assert problems(_set(_near()), registry) == []
    with pytest.raises(ValidationError, match="near_fact_id"):
        _set(_near(near_fact_id=None))
    with pytest.raises(ValidationError, match="near_fact_id"):
        _set(_q(near_fact_id="F-035"))


# Unknown, one side of a contradiction, an injection, only in v1, only in v2.
@pytest.mark.parametrize("fact_id", ["F-999", "F-006", "F-042", "F-045", "F-101"])
def test_near_fact_must_be_a_plain_fact_of_both_versions(registry: Registry, fact_id: str) -> None:
    assert any("near_fact_id" in p for p in problems(_set(_near(near_fact_id=fact_id)), registry))


def test_near_miss_has_no_answer(registry: Registry) -> None:
    answered = _near(expected_status="answered")
    assert any("status must be not_in_docs" in p for p in problems(_set(answered), registry))
    gold = {k: _q()[k] for k in ("gold_fact_ids", "gold_values", "gold_sections")}
    assert any("no gold facts" in p for p in problems(_set(_near(**gold)), registry))


@pytest.mark.parametrize("qtype", ["single_hop", "false_premise", "condition", "other_words"])
def test_types_with_one_fact(registry: Registry, qtype: str) -> None:
    assert problems(_set(_q(type=qtype)), registry) == []
    two = _q(type=qtype, gold_fact_ids=["F-035", "F-036"], gold_values=_values("F-035", "F-036"))
    assert problems(_set(two), registry) == [f"Q-001: {qtype} needs exactly one plain fact"]
    abstains = _q(type=qtype, expected_status="not_in_docs")
    assert any("status must be answered" in p for p in problems(_set(abstains), registry))


def test_comparison_needs_two_facts_but_not_two_sections(registry: Registry) -> None:
    two = _q(
        type="comparison",
        gold_fact_ids=["F-035", "F-036"],
        gold_values=_values("F-035", "F-036"),
    )
    assert problems(_set(two), registry) == []
    assert problems(_set(_q(type="comparison")), registry) == [
        "Q-001: comparison needs 2-3 plain facts"
    ]


@pytest.mark.parametrize("qtype", ["multi_hop", "comparison"])
@pytest.mark.parametrize("changed", ["F-045", "F-101"])  # only in v1, only in v2
def test_types_with_several_facts_need_both_versions(
    registry: Registry, qtype: str, changed: str
) -> None:
    gold = ["F-035", changed]
    bad = _set(_q(type=qtype, gold_fact_ids=gold, gold_values=_values(*gold)))
    assert any("must not use removed or added facts" in p for p in problems(bad, registry))


def test_missing_gap_is_a_coverage_problem(qset: QuestionSet, registry: Registry) -> None:
    trimmed = [q for q in qset.questions if q.gap_id != "G1"]
    assert any(
        "G1-G12" in p
        for p in coverage_problems(QuestionSet.model_construct(questions=trimmed), registry)
    )


def test_ids_must_be_sequential() -> None:
    with pytest.raises(ValidationError, match="sequential"):
        _set(_q(id="Q-002"))


def test_repeated_gold_fact_rejected() -> None:
    with pytest.raises(ValidationError, match="repeat"):
        _set(_q(gold_fact_ids=["F-035", "F-035"]))


def test_extra_field_rejected() -> None:
    with pytest.raises(ValidationError):
        Question.model_validate(_q(surprise=1))
