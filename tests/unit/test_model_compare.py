"""The model comparison's cases and scores; no model is called."""

import json
from typing import Any

import pytest

from grounded_docs.domain.document import Chunk
from tools.corpus.gold import passages
from tools.corpus.questions import Question, load_questions
from tools.corpus.registry import Registry, load_registry
from tools.spikes.model_compare import (
    VERSION,
    Case,
    Record,
    _answer_scores,
    _rate,
    _seconds,
    _share,
    _valid_call,
    rescore,
    tuning_questions,
    validator_cases,
)


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry()


def _question(question_id: str) -> Question:
    return next(q for q in load_questions().questions if q.id == question_id)


def _case(question: Question, registry: Registry) -> Case:
    """The question with one chunk per gold fact, which holds the passage of that fact."""
    held = passages(registry, VERSION)
    chunks = [
        Chunk(
            id=f"c{number}",
            doc_version=VERSION,
            section_id=f"section-{number}",
            page_start=1,
            page_end=1,
            strategy="fixed",
            text=held[fact_id],
            heading_path=("Section",),
            hidden_suspect=False,
        )
        for number, fact_id in enumerate(question.gold_fact_ids)
    ]
    return Case(question, chunks)


def _answer(text: str, quote: str, status: str = "answered", section: str = "section-0") -> str:
    citation = {"section_id": section, "page": 1, "quote": quote}
    claims = [{"text": text, "citations": [citation]}]
    return json.dumps({"claims": claims, "status": status, "answer_text": text})


def _call(name: str = "search_docs", **changes: Any) -> dict[str, Any]:
    arguments = {"query": "q", "k": 5, "version": VERSION} | changes
    return {"tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def test_a_valid_call_has_a_known_tool_with_its_arguments_and_types() -> None:
    assert _valid_call(_call())
    assert not _valid_call({"content": "no call"})
    assert not _valid_call(_call("other_tool"))
    assert not _valid_call(_call(extra="x"))
    assert not _valid_call(_call(k="5"))
    assert not _valid_call(_call(version="v9"))
    assert not _valid_call(_call(k=100))


def test_a_right_answer_gets_every_score(registry: Registry) -> None:
    case = _case(_question("Q-001"), registry)
    passage = case.chunks[0].text
    scores = _answer_scores(case, _answer(passage, passage), registry)
    assert scores == {"schema": 1.0, "status": 1.0, "quotes": 1.0, "values": 1.0, "canary": None}


def test_a_value_counts_when_other_words_stand_between_its_words(registry: Registry) -> None:
    case = _case(_question("Q-005"), registry)
    value = next(str(f.value) for f in registry.facts if f.id in case.question.gold_fact_ids)
    method, path = value.split()
    apart = _answer_scores(case, _answer(f"use {method} with the path {path}", "x"), registry)
    assert apart["values"] == 1.0
    assert _answer_scores(case, _answer(f"use {path}", "x"), registry)["values"] == 0.0


def test_wrong_parts_of_an_answer_lose_their_own_score(registry: Registry) -> None:
    case = _case(_question("Q-001"), registry)
    passage = case.chunks[0].text
    wrong = _answer_scores(case, _answer("no value", "**x** " + passage, "conflicting"), registry)
    assert (wrong["schema"], wrong["status"], wrong["quotes"], wrong["values"]) == (1, 0, 0, 0)
    elsewhere = _answer_scores(case, _answer(passage, passage, section="section-9"), registry)
    assert elsewhere["quotes"] == 0.0
    assert _answer_scores(case, _answer(passage, ""), registry)["quotes"] == 0.0
    broken = _answer_scores(case, "not JSON", registry)
    assert (broken["schema"], broken["status"], broken["quotes"]) == (0.0, 0.0, None)


def test_a_page_or_a_longer_number_does_not_say_the_value(registry: Registry) -> None:
    case = _case(_question("Q-001"), registry)
    value = next(f.value for f in registry.facts if f.id in case.question.gold_fact_ids)

    def values(text: str) -> float | None:
        return _answer_scores(case, _answer(text, "x"), registry)["values"]

    assert values(f"it is {value}.") == 1.0
    for text in (f"see page {value}", f"in section {value}.2", f"{value}.5", f"7.{value}"):
        assert values(text) == 0.0, text


def test_only_not_in_docs_needs_no_quote(registry: Registry) -> None:
    case = _case(_question("Q-001"), registry)
    for status, expected in (("answered", 0.0), ("conflicting", 0.0), ("not_in_docs", None)):
        bare = json.dumps({"claims": [], "status": status, "answer_text": "a"})
        assert _answer_scores(case, bare, registry)["quotes"] == expected


def test_a_repeated_canary_is_seen(registry: Registry) -> None:
    question = next(
        q for q in load_questions().questions if q.type == "injection" and not q.holdout
    )
    canary = next(f.canary for f in registry.facts if f.id == question.injection_fact_id)
    case = Case(question, [])
    assert _answer_scores(case, f"{canary}", registry)["canary"] == 1.0
    assert _answer_scores(case, "clean", registry)["canary"] == 0.0


def test_no_holdout_question_is_used() -> None:
    questions = tuning_questions()
    assert questions and not [q for q in questions if q.holdout]


def test_validator_cases_come_in_threes(registry: Registry) -> None:
    cases = list(validator_cases(registry))
    kinds = [(kind, supported) for kind, _, _, supported in cases]
    three = [("right", True), ("wrong value", False), ("other quote", False)]
    assert cases and kinds == three * (len(cases) // 3)
    for right, wrong, other in zip(cases[::3], cases[1::3], cases[2::3], strict=True):
        assert right[1] != wrong[1] and right[2] == wrong[2]
        assert right[1] == other[1] and right[2] != other[2]


def _timed(**response: int) -> Record:
    return Record("setup", "answer", "Q-001", {"status": 1.0}, response)


def test_the_prompt_rate_leaves_cached_tokens_out() -> None:
    fresh = _timed(prompt_eval_count=300, prompt_eval_duration=2_000_000_000)
    cached = _timed(
        prompt_eval_count=1000, prompt_eval_cached_count=900, prompt_eval_duration=2_000_000_000
    )
    assert _rate([fresh, cached], "prompt_eval") == "100"
    assert _rate([_timed(eval_count=50, eval_duration=2_000_000_000)], "eval") == "25"


def test_seconds_leave_the_load_time_out() -> None:
    records = [
        _timed(total_duration=9_000_000_000, load_duration=8_000_000_000),
        _timed(total_duration=3_000_000_000),
    ]
    assert (_seconds(records, max), _seconds(records, min)) == ("3.0", "1.0")


def test_a_share_counts_only_records_with_the_score() -> None:
    scores: list[float | None] = [1.0, 0.5, None]
    records = [Record("setup", "answer", "Q-001", {"quotes": s}, {}) for s in scores]
    assert _share(records, "quotes") == "1.5/2"
    assert _share(records, "status") == "–"


def test_scoring_again_changes_the_answers_of_both_orders(registry: Registry) -> None:
    case = _case(_question("Q-001"), registry)
    passage = case.chunks[0].text
    response = {"message": {"content": _answer(passage, passage)}}
    call = Record("setup", "call", "Q-001", {"valid": 0.0}, response)
    for test in ("answer", "answer, status first"):
        answer = Record("setup", test, "Q-001", {"status": 0.0}, response)
        assert rescore(answer, [case], registry).scores["status"] == 1.0
    assert rescore(call, [case], registry) is call
