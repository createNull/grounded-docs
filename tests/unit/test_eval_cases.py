"""The cases of the corpus: the generated file, and what it is made from."""

from collections.abc import Sequence
from functools import cache

import pytest

from grounded_docs.agent import loop
from grounded_docs.evals import cases as cases_module
from grounded_docs.evals.cases import EvalCase, EvalSet, choose_cases, load_cases
from grounded_docs.evals.retrieval import holds
from grounded_docs.ingest.pdf import PdfSource
from tools.corpus.eval_cases import EVAL_CASES_PATH, SMOKE, render_eval_cases
from tools.corpus.questions import HARD_TYPES, TYPES, load_questions
from tools.corpus.registry import load_registry
from tools.corpus.render import BUILD_DIR, VERSIONS


@cache
def real() -> EvalSet:
    return load_cases(EVAL_CASES_PATH.read_text(encoding="utf-8"))


def ids(chosen: Sequence[EvalCase]) -> list[str]:
    return [case.case_id for case in chosen]


def test_the_eval_cases_file_is_up_to_date() -> None:
    assert EVAL_CASES_PATH.read_text(encoding="utf-8") == render_eval_cases()


@pytest.mark.parametrize("version", VERSIONS)
def test_every_fact_has_its_passage_in_its_section(version: str) -> None:
    document = PdfSource(BUILD_DIR / f"docs-{version}.pdf", version).load()
    texts = {section.section_id: section.text for section in document.sections}
    facts = [fact for fact in real().facts if fact.version == version]
    assert facts
    for fact in facts:
        assert holds(texts[fact.section_id], fact.passage), fact.id


def test_v1_asks_every_question_and_v2_those_that_change() -> None:
    questions = load_questions().questions
    every = ids(choose_cases(real(), "full", True))
    assert every == [f"{q.id}/v1" for q in questions] + [
        f"{q.id}/v2" for q in questions if q.v2_expected is not None
    ]


def test_a_value_is_that_of_its_version() -> None:
    changed = next(f for f in load_registry().facts if f.v2 is not None and hasattr(f.v2, "value"))
    values = {f.version: f.value for f in real().facts if f.id == changed.id}
    assert values["v1"] != values["v2"]


def test_the_smoke_suite_is_15_cases_of_v1_with_all_but_the_hard_types() -> None:
    smoke = choose_cases(real(), "smoke", True)
    assert [case.question_id for case in smoke] == list(SMOKE)
    assert len(set(SMOKE)) == 15
    assert {case.version for case in smoke} == {"v1"}
    assert {case.split for case in smoke} == {"dev"}
    assert {case.type for case in smoke} == set(TYPES) - set(HARD_TYPES)


def test_the_hard_suite_is_every_case_of_the_hard_types() -> None:
    every = choose_cases(real(), "full", True)
    hard = choose_cases(real(), "hard", True)
    assert hard == tuple(case for case in every if case.type in HARD_TYPES)
    assert {case.type for case in hard} == set(HARD_TYPES)
    assert {case.version for case in hard} == set(VERSIONS)
    assert {case.split for case in choose_cases(real(), "hard", False)} == {"dev"}


def test_holdout_cases_are_left_out_unless_asked_for() -> None:
    held = {q.id for q in load_questions().questions if q.holdout}
    without = choose_cases(real(), "full", False)
    with_them = choose_cases(real(), "full", True)
    assert held
    assert not held & {case.question_id for case in without}
    assert held <= {case.question_id for case in with_them}


def test_the_holdout_suite_is_every_holdout_case_and_needs_the_switch() -> None:
    every = choose_cases(real(), "full", True)
    assert choose_cases(real(), "holdout", True) == tuple(c for c in every if c.split == "holdout")
    with pytest.raises(ValueError, match="need --holdout"):
        choose_cases(real(), "holdout", False)


def test_gold_facts_are_those_of_the_version_of_the_case() -> None:
    both = [case for case in real().cases if case.version == "v2" and case.gold_fact_ids]
    assert both
    for case in both:
        assert {fact.version for fact in real().gold(case)} == {"v2"}
        assert tuple(fact.id for fact in real().gold(case)) == case.gold_fact_ids
    v1 = next(c for c in real().cases if c.version == "v1" and c.gold_fact_ids)
    assert {fact.version for fact in real().gold(v1)} == {"v1"}


def test_an_unknown_suite_names_the_known_ones() -> None:
    with pytest.raises(ValueError, match="the suites are: full, hard, holdout, smoke"):
        choose_cases(real(), "other", False)


def test_the_question_length_is_that_of_the_agent() -> None:
    assert cases_module.MAX_QUESTION_CHARS == loop.MAX_QUESTION_CHARS


def changed_set(update: dict[str, object]) -> str:
    data = real().model_dump(mode="json")
    data["cases"][0].update(update)
    return EvalSet.model_validate(data, strict=False).model_dump_json()


@pytest.mark.parametrize(
    ("update", "said"),
    [
        ({"gold_fact_ids": ["F-999"]}, "does not have"),
        ({"gold_fact_ids": []}, "gold facts exactly unless"),
        ({"expected_status": "not_in_docs"}, "gold facts exactly unless"),
        ({"question": "\u200b "}, "needs a question"),
        ({"question": "x" * 1001}, "needs a question"),
    ],
)
def test_a_case_that_cannot_be_scored(update: dict[str, object], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        changed_set(update)


def test_ids_must_be_unique() -> None:
    data = real().model_dump(mode="json")
    for name, said in (("cases", "case ID"), ("facts", "twice")):
        doubled = data | {name: [*data[name], data[name][0]]}
        with pytest.raises(ValueError, match=said):
            EvalSet.model_validate(doubled, strict=False)
