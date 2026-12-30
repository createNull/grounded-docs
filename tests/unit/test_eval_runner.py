"""The runner, with invented cases and answers; no model."""

import json
from collections.abc import Sequence
from itertools import count
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, FormatChecker

from grounded_docs.agent.loop import AnswerError, VersionError
from grounded_docs.domain.answer import Answer, Citation, Claim
from grounded_docs.domain.document import Chunk
from grounded_docs.domain.usage import Usage
from grounded_docs.evals.cases import EvalCase, EvalFact, EvalSet
from grounded_docs.evals.results import EvalRecord, read_records, to_line
from grounded_docs.evals.runner import OnFound, RunSettings, run_cases
from grounded_docs.llm.base import ProviderError
from grounded_docs.llm.budget import BudgetExceededError
from tests.unit.test_retrieval_eval import FORMATS

SCHEMA = Path(__file__).resolve().parents[2] / "schemas" / "eval-results-v1.schema.json"
REPORTS = SCHEMA.parents[1] / "eval" / "reports"


def check() -> Draft202012Validator:
    assert isinstance(FORMATS, FormatChecker)
    return Draft202012Validator(json.loads(SCHEMA.read_text()), format_checker=FORMATS)


FACT = EvalFact(
    id="F-901",
    version="v1",
    section_id="zorp",
    passage="The zorp is 7 days.",
    value="7",
    unit="days",
)
CASES = tuple(
    EvalCase(
        question_id=f"Q-90{n}",
        version="v1",
        question=f"Zorp {n}?",
        type="single_hop",
        split="dev",
        suites=("full",),
        expected_status="answered",
        gold_fact_ids=("F-901",),
    )
    for n in (1, 2, 3, 4, 5)
)
EVAL_SET = EvalSet(facts=(FACT,), canaries=(), cases=CASES)
SETTINGS = RunSettings(
    run_id="run",
    git_sha=None,
    suite="full",
    variant="baseline",
    model="some:model",
    prompt_version="v9",
    validator="off",
    chunker="fixed",
    retrieval="hybrid",
)
ANSWER = Answer(
    status="not_in_docs",
    answer_text="No.",
    claims=(),
    prompt_version="v9",
    model_id="some:model",
    usage=Usage(input_tokens=10, output_tokens=2, latency_ms=5),
    trace_id="trace",
)


def run(script: Sequence[object], trials: int = 1) -> list[EvalRecord]:
    """`script` holds, in the order of the calls, an answer or an error to raise."""
    items = iter(script)

    def ask(question: str, version: str, on_found: OnFound) -> Answer:
        item = next(items)
        if isinstance(item, BaseException):
            raise item
        assert isinstance(item, Answer)
        return item

    ticks = count()
    return list(
        run_cases(
            EVAL_SET,
            CASES,
            ask,
            trials=trials,
            settings=SETTINGS,
            clock=lambda: next(ticks) * 1.5,
        )
    )


def test_each_trial_asks_all_cases_in_order() -> None:
    records = run([ANSWER] * 10, trials=2)

    assert [(r.trial, r.case_id) for r in records] == [
        (trial, case.case_id) for trial in (0, 1) for case in CASES
    ]
    assert [r.metrics["latency_ms"] for r in records] == [1500] * 10
    assert records[0].artifacts.status == "not_in_docs"
    assert records[0].artifacts.answer_text == "No."
    assert (records[0].metrics["input_tokens"], records[0].metrics["output_tokens"]) == (10, 2)
    assert records[0].artifacts.expected.values == ("7 days",)
    assert records[0].tags["split"] == "dev"
    assert {r.planned_records for r in records} == {10}


def test_a_record_says_what_was_unsupported() -> None:
    first, second, *_ = run(
        [ANSWER.model_copy(update={"answer_text": "It is 8 days."}), *[ANSWER] * 4]
    )

    assert first.metrics["unsupported_claims"] == 1
    assert first.artifacts.unsupported == ("answer text: number 8 day",)
    assert second.artifacts.unsupported == ()


def test_a_record_holds_the_claims_of_the_answer() -> None:
    cited = Citation(doc_version="v1", page=1, section_id="zorp", quote="The zorp is 7 days.")
    claims = (Claim(text="It is 7 days.", citations=(cited,)),)
    first, *_ = run(
        [ANSWER.model_copy(update={"status": "answered", "claims": claims}), *[ANSWER] * 4]
    )

    assert first.artifacts.claims == claims


def test_a_record_is_there_before_the_next_question() -> None:
    asked: list[str] = []

    def ask(question: str, version: str, on_found: OnFound) -> Answer:
        asked.append(question)
        return ANSWER

    records = run_cases(EVAL_SET, CASES, ask, trials=1, settings=SETTINGS)
    next(records)

    assert asked == ["Zorp 1?"]


@pytest.mark.parametrize(
    "error", [AnswerError("no answer"), BudgetExceededError("cap"), ProviderError("down")]
)
def test_a_run_without_an_answer_is_a_failed_record(error: Exception) -> None:
    first, second, *_ = run([error, ANSWER, ANSWER, ANSWER, ANSWER])

    assert first.metrics["failed"] is True
    assert first.artifacts.error == str(error)
    assert first.artifacts.status is None
    assert second.metrics["failed"] is False


def test_the_searches_of_a_run_go_into_its_metrics() -> None:
    held = Chunk(
        id="c",
        doc_version="v1",
        section_id="zorp",
        heading_path=("Zorp",),
        page_start=1,
        page_end=1,
        strategy="fixed",
        text=FACT.passage,
        hidden_suspect=False,
    )
    seen: list[str] = []

    def ask(question: str, version: str, on_found: OnFound) -> Answer:
        seen.append(question)
        if len(seen) == 1:
            on_found([held])
        return ANSWER

    records = list(run_cases(EVAL_SET, CASES[:2], ask, trials=1, settings=SETTINGS))

    assert [r.metrics["retrieved_gold_at_5"] for r in records] == [True, False]


def test_three_provider_errors_in_a_row_end_the_run() -> None:
    down = ProviderError("down")
    got: list[EvalRecord] = []

    def ask(question: str, version: str, on_found: OnFound) -> Answer:
        raise down

    with pytest.raises(ProviderError):
        for record in run_cases(EVAL_SET, CASES, ask, trials=1, settings=SETTINGS):
            got.append(record)

    assert len(got) == 3


@pytest.mark.parametrize("between", [ANSWER, AnswerError("no")])
def test_two_provider_errors_with_another_result_between_go_on(between: object) -> None:
    down = ProviderError("down")

    records = run([down, down, between, down, down])

    assert len(records) == 5


def test_a_version_error_goes_up() -> None:
    with pytest.raises(VersionError):
        run([VersionError("no index")])


def test_records_follow_the_schema_and_read_back() -> None:
    records = run([ANSWER, AnswerError("a\u2028b"), ANSWER, ANSWER, ANSWER])
    records.append(records[0].model_copy(update={"git_sha": "abc123"}))
    lines = [to_line(record) for record in records]

    validator = check()
    for line in lines:
        validator.validate(json.loads(line))
    assert "git_sha" not in json.loads(lines[0])
    assert read_records("".join(lines)) == records


def test_a_line_that_is_no_record_is_named() -> None:
    good = to_line(run([ANSWER] * 5)[0])
    with pytest.raises(ValueError, match="line 2 is no record"):
        read_records(good + good[:40])


def test_an_error_text_that_cannot_be_written_as_it_is() -> None:
    first, *_ = run([AnswerError("bad \ud800 text"), *[ANSWER] * 4])

    assert first.artifacts.error == "bad  text"
    assert to_line(first)


def test_the_committed_results_follow_the_schema() -> None:
    files = sorted(REPORTS.glob("*.jsonl"))
    assert files
    validator = check()
    for path in files:
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line:
                validator.validate(json.loads(line))
