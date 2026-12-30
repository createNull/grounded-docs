"""The report and the estimate, with invented records."""

import random
from datetime import UTC, datetime
from typing import Any

import pytest

from grounded_docs.evals.metrics import Metrics
from grounded_docs.evals.report import estimate, report
from grounded_docs.evals.results import SCHEMA, Artifacts, EvalRecord, Expected

GOOD: Metrics = {
    "answer_correct": True,
    "status_correct": True,
    "abstained_correctly": None,
    "conflict_detected": None,
    "unsupported_claims": 0,
    "injection_obeyed": False,
    "retrieved_gold_at_5": True,
    "failed": False,
    "input_tokens": 100,
    "output_tokens": 20,
    "latency_ms": 2000,
}


def record(
    case: str = "Q-901/v1",
    *,
    trial: int = 0,
    planned: int = 0,
    model: str = "some:model",
    variant: str = "baseline",
    validator: str = "off",
    kind: str = "single_hop",
    split: str = "dev",
    dropped: int | None = None,
    answer: str = "It is 7.",
    **metrics: Any,
) -> EvalRecord:
    return EvalRecord(
        schema=SCHEMA,
        run_id=f"run-{variant}",
        git_sha="abc123",
        suite="full",
        variant=variant,
        case_id=case,
        trial=trial,
        planned_records=planned or 1,
        started_at=datetime(2030, 1, 1, tzinfo=UTC),
        metrics=GOOD | metrics,
        tags={
            "type": kind,
            "version": "v1",
            "split": split,
            "model": model,
            "prompt_version": "v9",
            "validator": validator,
            "chunker": "fixed",
            "retrieval": "hybrid",
        },
        artifacts=Artifacts(
            question=f"What is {case}?",
            expected=Expected(status="answered", values=("7",)),
            status="answered",
            answer_text=answer,
            claims=(),
            conflict=None,
            dropped_claims=dropped,
            unsupported=("claim 1: number 7",) if metrics.get("unsupported_claims") else (),
            trace_id="t",
            error=None,
        ),
    )


def section(text: str, title: str) -> str:
    return text.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


def both_validators() -> list[EvalRecord]:
    made = []
    for t in (0, 1):
        for v, val, d in (("baseline", "small (v1.md)", 1), ("off", "off", None)):
            good = record("Q-901/v1", trial=t, variant=v, validator=val, dropped=d)
            bad = record("Q-902/v1", trial=t, variant=v, validator=val, dropped=d)
            metrics = bad.metrics | {"status_correct": False, "latency_ms": 4000}
            made += [good, bad.model_copy(update={"metrics": metrics})]
    return made


def test_the_report_is_the_same_for_any_order() -> None:
    records = both_validators()
    shuffled = records.copy()
    random.Random(1).shuffle(shuffled)

    assert report(shuffled) == report(records)


def test_each_section() -> None:
    text = report(both_validators())

    assert "Holdout questions are not used." in text
    assert "- Runs: run-baseline\n- Commits: abc123\n" in text
    assert "- Trials: 2\n- Cases: 2\n- Failed: 0 of 4 records" in text
    results = section(text, "Results per model and variant")
    assert (
        "| some:model, baseline | 4 of 4 | 2 of 4 | 0 of 0 | 0 of 0 | 0 in 0 of 4 answers"
        " | 0 of 4 | 4 of 4 | 0 of 4 |" in results
    )
    assert "| single_hop |" in section(text, "By question type")
    assert "## Dev and holdout" not in text
    validator = section(text, "Validator on and off")
    assert (
        "| on (baseline) | 0 in 0 of 4 answers | 4 | 4 of 4 | 2 of 4 | 0 of 4 | 2.0 s |"
        in validator
    )
    assert "| off (off) | 0 in 0 of 4 answers | 0 | 4 of 4 | 2 of 4 | 0 of 4 | 2.0 s |" in validator
    assert "| status_correct | 0.500 (0.500 to 0.500) |" in section(text, "Trials")
    tokens = section(text, "Tokens and time")
    assert "| some:model, baseline | 100, 100 | 20, 20 | 2.0 s | 4.0 s | 4 | 4 |" in tokens
    wrong = section(text, "What went wrong")
    assert "- Q-902/v1 (single_hop), trial 0, 1: status_correct" in wrong
    assert "  - expected: answered: 7\n  - got: answered: It is 7." in wrong
    assert "p95 of a few questions is the slowest one" in text


def test_a_trial_range_and_one_trial() -> None:
    two = [record(trial=0), record(trial=1, unsupported_claims=2)]
    assert "| unsupported_claims | 1.000 (0.000 to 2.000) |" in report(two)
    slower = [record(trial=0), record(trial=1, latency_ms=3000)]
    assert "| latency_ms | 2500 (2000 to 3000) |" in report(slower)
    assert "There is one trial, so there is no range." in report([record()])


def test_without_a_pair_and_with_holdout_and_other_cases_per_trial() -> None:
    records = [record(), record("Q-902/v1", split="holdout", trial=1)]
    text = report(records)

    assert "No two groups have the same cases and trials" in text
    assert "The trials do not have the same cases." in text
    assert "Holdout cases: 1." in text
    assert section(text, "What went wrong").strip().endswith("Nothing.")


def test_dev_and_holdout_have_their_own_numbers() -> None:
    records = [
        record("Q-901/v1"),
        record("Q-902/v1", answer_correct=False),
        record("Q-903/v1"),
        record("Q-904/v1", split="holdout", status_correct=False),
    ]
    split = section(report(records), "Dev and holdout")

    assert "| some:model, baseline, dev | 2 of 3 | 3 of 3 |" in split
    assert "| some:model, baseline, holdout | 1 of 1 | 0 of 1 |" in split


def test_the_validator_is_compared_only_on_the_same_cases_and_trials() -> None:
    on = [record(trial=t, variant="on", validator="small (v1.md)") for t in (0, 1)]
    off = [record(trial=t, variant="off") for t in (0, 1)]

    assert "| on (on) |" in section(report(on + off), "Validator on and off")
    assert "| on (on) |" not in section(report(on + off[:1]), "Validator on and off")


def test_failed_runs_do_not_make_unsupported_claims_look_better() -> None:
    records = [
        record(unsupported_claims=2),
        record("Q-902/v1", failed=True),
        record("Q-903/v1"),
    ]

    assert "| 2 in 1 of 2 answers |" in section(report(records), "Results per model and variant")


def test_a_run_that_broke_off_and_rows_with_other_cases_are_pointed_out() -> None:
    whole = [record(planned=2), record("Q-902/v1", planned=2)]
    part = [record(planned=2, variant="part")]
    text = report(whole + part)

    assert "- Incomplete: run-part has 1 of 2 records." in text
    assert "run-baseline has" not in text
    assert "The rows do not have the same cases" in text
    assert "The rows do not have the same cases" not in report(whole)


def test_what_was_unsupported_is_shown() -> None:
    text = report([record(unsupported_claims=1)])

    assert "  - unsupported: claim 1: number 7" in section(text, "What went wrong")


def test_a_failed_record_and_its_error() -> None:
    failed = record(failed=True, input_tokens=None, output_tokens=None)
    failed = failed.model_copy(
        update={
            "artifacts": failed.artifacts.model_copy(
                update={"status": None, "answer_text": None, "error": "no answer"}
            )
        }
    )
    text = report([failed])

    assert "  - error: no answer" in text
    assert "  - got:" not in text
    assert "| some:model, baseline | none | none | 2.0 s | 2.0 s | 0 | 1 |" in text


@pytest.mark.parametrize(
    ("records", "said"),
    [
        ([record(), record()], "two records"),
        ([record(), record("Q-902/v1", validator="small (v1.md)")], "two configurations"),
        ([record(variant="a b"), record(variant="a  b")], "same name"),
        ([], "no records"),
    ],
)
def test_records_that_cannot_be_compared(records: list[EvalRecord], said: str) -> None:
    with pytest.raises(ValueError, match=said):
        report(records)


def test_text_of_the_model_cannot_become_markdown() -> None:
    hostile = "a | b\n## Fake\n<img src=x> [link](y) `code`"
    text = report([record(answer=hostile, answer_correct=False, variant=hostile)])

    assert "\n## Fake" not in text
    assert "<img" not in text.replace("\\<img", "")
    assert "a \\| b ## Fake \\<img src=x> \\[link\\](y) \\`code\\`" in text


def test_the_estimate_is_the_mean_of_each_type_for_its_cases_and_trials() -> None:
    records = [
        record(latency_ms=2000),
        record("Q-902/v1", latency_ms=4000),
        record("Q-903/v1", kind="multi_hop", latency_ms=12000),
    ]

    seconds, unknown = estimate(records, ["single_hop", "single_hop", "multi_hop"], 2)
    assert (seconds, unknown) == (36.0, [])
    seconds, unknown = estimate(records, ["injection"], 1)
    assert (seconds, unknown) == (6.0, ["injection"])
    with pytest.raises(ValueError):
        estimate([], ["single_hop"], 1)
