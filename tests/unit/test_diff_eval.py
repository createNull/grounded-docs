"""The score, with invented results that cite the real passages of the corpus."""

import json
from dataclasses import replace
from functools import cache
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from grounded_docs.diffing.answers import AnswerDiff, DiffQuestion, Group, Outcome
from grounded_docs.domain.answer import Answer, Citation, Claim
from grounded_docs.domain.document import Document
from grounded_docs.domain.usage import Usage
from grounded_docs.ingest.pdf import PdfSource
from tools.corpus.changes import CHANGES_PATH
from tools.corpus.diff_eval import (
    Entry,
    Truth,
    answer_results,
    build_truth,
    load_diffs,
    metrics,
    other_sections,
    record,
    report,
    section_detected,
    status_correct,
    write_reports,
)
from tools.corpus.gold import fact_sections
from tools.corpus.questions import load_questions
from tools.corpus.registry import load_registry
from tools.corpus.render import BUILD_DIR, REPO_ROOT, VERSIONS, Version


@cache
def _corpus(version: Version) -> Document:
    return PdfSource(BUILD_DIR / f"docs-{version}.pdf", version).load()


@cache
def _real_truth() -> Truth:
    return build_truth(
        {"v1": _corpus("v1"), "v2": _corpus("v2")},
        load_registry(),
        load_questions(),
        CHANGES_PATH.read_text(encoding="utf-8"),
    )


def _tuning_ids() -> list[str]:
    return [q.id for q in load_questions().questions if not q.holdout]


def _truth(gold: list[tuple[str, ...]]) -> Truth:
    """The real truth, with the first tuning questions asking for the facts of `gold`."""
    truth = _real_truth()
    questions = dict(truth.questions)
    for question_id, facts in zip(_tuning_ids(), gold, strict=False):
        questions[question_id] = questions[question_id].model_copy(
            update={"gold_fact_ids": list(facts)}
        )
    return replace(truth, questions=questions)


def _citation(version: Version, fact_id: str) -> Citation:
    passage = _real_truth().passages[version][fact_id]
    section_id = fact_sections(_corpus(version), {fact_id: passage})[fact_id]
    return Citation(doc_version=version, page=1, section_id=section_id, quote=passage)


def _answer(*citations: Citation) -> Answer:
    return Answer(
        status="answered" if citations else "not_in_docs",
        answer_text="Text.",
        claims=tuple(Claim(text="Claim.", citations=(c,)) for c in citations),
        prompt_version="v9",
        model_id="some:model",
        usage=Usage(input_tokens=10, output_tokens=2, latency_ms=1500),
        trace_id="t",
    )


def _diff(
    question_id: str,
    outcome: Outcome,
    *,
    group: Group = "affected",
    gone: tuple[Citation, ...] = (),
    added: tuple[Citation, ...] = (),
) -> AnswerDiff:
    failed = outcome == "failed"
    return AnswerDiff(
        question=DiffQuestion(id=question_id, question="Why | not\n<b>?", sections=()),
        group=group,
        outcome=outcome,
        versions=("v1", "v2"),
        old=_answer(*gone),
        new=None if failed else _answer(*added),
        gone=gone,
        added=added,
        error="v2: no [room](x)" if failed else None,
    )


def _detecting(question_id: str, entry: Entry) -> AnswerDiff:
    fact_id = entry.change.fact_ids[0]
    if entry.kind == "added":
        return _diff(question_id, "changed", added=(_citation("v2", fact_id),))
    return _diff(question_id, "changed", gone=(_citation("v1", fact_id),))


def _all_asked() -> tuple[Truth, list[AnswerDiff]]:
    entries = _real_truth().entries
    truth = _truth([(e.change.fact_ids[0],) for e in entries])
    diffs = [_detecting(i, e) for i, e in zip(_tuning_ids(), entries, strict=False)]
    return truth, diffs


def _found(truth: Truth, diffs: list[AnswerDiff]) -> list[bool | None]:
    return [detected for _, _, detected in answer_results(truth, diffs)]


def test_every_change_detected() -> None:
    truth, diffs = _all_asked()

    assert _found(truth, diffs) == [True] * len(truth.entries)
    text = report(truth, diffs, run_id="r", sha="abc")
    count = len(truth.entries)
    assert f"Detected {count} of the {count} changes with an answered question." in text
    assert f"Detected {count} of {count} changes" in text


def test_a_missed_change_and_one_that_no_question_asks_about() -> None:
    truth, diffs = _all_asked()
    diffs[0] = _diff(diffs[0].question.id, "unchanged")
    del diffs[1]

    found = _found(truth, diffs)

    assert found[:2] == [False, None]
    assert found[2:] == [True] * (len(truth.entries) - 2)
    text = report(truth, diffs, run_id="r", sha="abc")
    count = len(truth.entries)
    said = f"Detected {count - 2} of the {count - 1} changes with an answered question."
    assert f"{said} The list has {count}." in text


def test_a_failed_question_does_not_count_as_a_missed_change() -> None:
    truth, diffs = _all_asked()
    diffs[0] = _diff(diffs[0].question.id, "failed")

    assert _found(truth, diffs)[0] is None
    assert "| not answered |" in report(truth, diffs, run_id="r", sha="abc")


def test_an_entry_names_the_sections_that_must_differ() -> None:
    truth = _real_truth()
    differing = [(c.section_id, c.kind) for c in truth.changes]

    for entry in truth.entries:
        assert {(i, entry.kind) for i in entry.sections} <= set(differing)
        holding = {
            _citation("v2" if entry.kind == "added" else "v1", i) for i in entry.change.fact_ids
        }
        assert {c.section_id for c in holding} <= set(entry.sections)
    (added,) = (e for e in truth.entries if e.kind == "added")
    # The whole new part, also its sections without a fact.
    assert list(added.sections) == [i for i, kind in differing if kind == "added"]
    known = {i for e in truth.entries for i in e.sections}
    others = other_sections(truth)
    assert others and [c for c in truth.changes if c.section_id not in known] == others
    text = report(truth, [], run_id="r", sha="abc")
    assert all(f"\n- {c.kind}: {c.section_id}\n" in text for c in others)


def test_an_entry_is_not_detected_if_one_of_its_sections_does_not_differ() -> None:
    truth = _real_truth()
    (added,) = (e for e in truth.entries if e.kind == "added")
    fewer = tuple(c for c in truth.changes if c.section_id != added.sections[-1])

    assert section_detected(added, truth)
    assert not section_detected(added, replace(truth, changes=fewer))


def test_one_of_two_questions_is_enough_to_detect_a_change() -> None:
    entry = _real_truth().entries[0]
    truth = _truth([(entry.change.fact_ids[0],)] * 2)
    first, second = _tuning_ids()[:2]

    diffs = [_diff(first, "unchanged"), _detecting(second, entry)]

    assert _found(truth, diffs)[0] is True


def test_a_passage_of_another_fact_does_not_detect_a_change() -> None:
    truth, diffs = _all_asked()
    other = diffs[1].gone
    diffs[0] = _diff(diffs[0].question.id, "changed", gone=other)

    assert _found(truth, diffs)[0] is False
    measured = metrics(diffs[0], truth)
    assert (measured["change_detected"], measured["false_change"]) == (False, True)


def test_false_changes_failed_and_unstable() -> None:
    truth = _truth([(), (), ()])
    first, second, third = _tuning_ids()[:3]
    diffs = [
        _diff(first, "changed", group="control"),
        _diff(second, "failed"),
        _diff(third, "unstable"),
        _diff(first, "unchanged"),
    ]

    assert metrics(diffs[0], truth)["false_change"] is True
    assert metrics(diffs[0], truth)["change_detected"] is None
    failed = metrics(diffs[1], truth)
    assert failed.pop("failed") is True
    assert set(failed.values()) == {None}
    assert metrics(diffs[2], truth)["unstable"] is True
    text = report(truth, diffs, run_id="r", sha="abc")
    assert f"| affected | 2 | 0 |  |\n| control | 1 | 1 | {first} |" in text
    assert f"- {second} failed: v2: no \\[room\\](x)" in text
    assert f"- {third} unstable" in text


def test_the_status_of_both_answers_is_checked_against_their_version() -> None:
    truth = _real_truth()
    fact_of = {
        kind: next(e.change.fact_ids for e in truth.entries if e.kind == kind)
        for kind in ("added", "removed")
    }
    questions = [q for q in truth.questions.values() if not q.holdout]
    added, removed = (
        next(q for q in questions if set(q.gold_fact_ids) & set(fact_of[kind]))
        for kind in ("added", "removed")
    )
    new_fact = _citation("v2", added.gold_fact_ids[0])
    old_fact = _citation("v1", removed.gold_fact_ids[0])
    diffs = [
        _diff(added.id, "changed", added=(new_fact,)),
        _diff(removed.id, "changed", gone=(old_fact,)),
        _diff(removed.id, "unstable", added=(new_fact,)),
        _diff(removed.id, "failed"),
    ]

    assert [status_correct(d, truth) for d in diffs] == [
        (True, True),
        (True, True),
        (False, False),
        None,
    ]
    assert metrics(diffs[0], truth)["new_status_correct"] is True
    assert metrics(diffs[2], truth)["old_status_correct"] is False
    text = report(truth, diffs, run_id="r", sha="abc")
    assert f"| v1 | 3 | 1 | {removed.id} |\n| v2 | 3 | 1 | {removed.id} |" in text


def test_a_change_that_is_expected_is_no_false_change() -> None:
    truth, diffs = _all_asked()

    assert {metrics(d, truth)["false_change"] for d in diffs} == {False}
    text = report(truth, diffs, run_id="r", sha="abc")
    assert f"| affected | {len(diffs)} | 0 |  |\n| control | 0 | 0 |  |" in text


def test_the_changed_answers_and_the_cost() -> None:
    truth = _real_truth()
    entry = next(e for e in truth.entries if e.kind == "changed")
    old, new = (_citation(v, entry.change.fact_ids[0]) for v in VERSIONS)
    first, second = _tuning_ids()[:2]
    slow = Usage(input_tokens=1, output_tokens=1, latency_ms=10_000)
    changed = _diff(first, "changed", gone=(old,), added=(new,))
    assert changed.new is not None
    changed = changed.model_copy(update={"new": changed.new.model_copy(update={"usage": slow})})

    text = report(truth, [changed, _diff(second, "unchanged")], run_id="r", sha="abc")

    assert f"- page 1, {old.section_id}, not the same in v2: " in text
    assert f"- page 1, {new.section_id}, not the same in v1: " in text
    assert f"### {second}" not in text
    assert "- Answers: 4\n- Tokens: 31 input, 7 output" in text
    assert "- Seconds: 14.5 total, 1.5 median per answer" in text


def test_the_report_says_how_many_questions_were_left_out() -> None:
    truth = _real_truth()
    asked = sorted(truth.affected)[0]
    other = next(i for i in _tuning_ids() if i not in truth.affected)

    text = report(
        truth, [_diff(asked, "unchanged"), _diff(other, "unchanged")], run_id="r", sha="abc"
    )

    assert f"about changed sections: 1 of {len(truth.affected)}\n- Control questions: 1" in text


def test_text_of_documents_and_models_stays_on_one_line_and_is_escaped() -> None:
    truth, diffs = _all_asked()

    text = report(truth, diffs, run_id="r", sha="abc")

    assert "Why \\| not \\<b>?" in text
    assert "Holdout questions are not used." in text


def test_the_records_follow_the_schema() -> None:
    truth, diffs = _all_asked()
    diffs.append(_diff(_tuning_ids()[-1], "failed", group="control"))
    schema = json.loads(
        (REPO_ROOT / "schemas" / "eval-results-v1.schema.json").read_text(encoding="utf-8")
    )
    for diff in diffs:
        made = record(diff, truth, run_id="r", sha="abc", model="m", prompt_version="v9")
        Draft202012Validator(schema).validate(made)
        assert made["case_id"] == f"{diff.question.id}/v1-v2"
        assert made["metrics"]["failed"] == (diff.outcome == "failed")


def test_the_reports_are_named_after_the_day_the_commit_and_the_model(tmp_path: Path) -> None:
    truth, diffs = _all_asked()

    markdown, jsonl = write_reports(truth, diffs, tmp_path, day="2026-01-02", sha="abc")

    assert markdown.name == "diff-2026-01-02-abc-some-model.md"
    assert jsonl.name == "diff-2026-01-02-abc-some-model.jsonl"
    assert len(jsonl.read_text(encoding="utf-8").splitlines()) == len(diffs)


def test_the_results_file_is_read_and_holdout_questions_are_refused() -> None:
    truth, diffs = _all_asked()
    text = "".join(d.model_dump_json() + "\n" for d in diffs)

    assert load_diffs(text, truth) == diffs
    separated = diffs[0].model_copy(update={"error": "one\u2028two\x85three"})
    assert load_diffs(separated.model_dump_json() + "\n", truth) == [separated]

    holdout = next(q.id for q in load_questions().questions if q.holdout)
    with pytest.raises(ValueError, match=holdout):
        load_diffs(_diff(holdout, "unchanged").model_dump_json(), truth)
    with pytest.raises(ValueError, match="Q-999"):
        load_diffs(_diff("Q-999", "unchanged").model_dump_json(), truth)
    turned = diffs[0].model_copy(update={"versions": ("v2", "v1")})
    with pytest.raises(ValueError, match="compares"):
        load_diffs(turned.model_dump_json(), truth)
    with pytest.raises(ValueError, match="two results"):
        load_diffs(text + text, truth)
