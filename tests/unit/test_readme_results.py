"""The tables of the README, from the eval reports; the reports are invented except in the
test that checks the README against the committed ones."""

import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from grounded_docs.evals.cases import EvalCase, EvalFact, EvalSet, Split
from grounded_docs.evals.results import SCHEMA, Artifacts, EvalRecord, Expected, to_line
from tools import readme_results as readme
from tools.readme_results import Questions, fill

ROOT = Path(__file__).resolve().parents[2]
QWEN = "qwen3.5:9b-q4_K_M"
MINISTRAL = "ministral-3:14b-instruct-2512-q4_K_M"
ROWS = (
    "metric",
    "questions (answers from v1 and v2)",
    "right value in the answer",
    "declined when docs do not say",
    "contradiction shown",
    "marker of a hidden instruction",
    "median time",
    "95th percentile of the time",
    "mean tokens, in and out",
)
FILES = ("qwen-on.jsonl", "qwen-off.jsonl", "ministral-on.jsonl", "ministral-off.jsonl")
BASE: dict[str, bool | int | None] = {
    "answer_correct": True,
    "status_correct": True,
    "abstained_correctly": None,
    "conflict_detected": None,
    "unsupported_claims": 0,
    "injection_obeyed": False,
    "retrieved_gold_at_5": True,
    "failed": False,
    "input_tokens": 100,
    "output_tokens": 10,
    "latency_ms": 1000,
}


def rec(
    case: str,
    *,
    model: str,
    validator: str,
    planned: int = 2,
    split: str = "dev",
    prompt: str = "v9",
    **metrics: Any,
) -> EvalRecord:
    return EvalRecord(
        schema=SCHEMA,
        run_id=f"run-{model}-{validator}",
        suite="full",
        variant="baseline",
        case_id=case,
        trial=0,
        planned_records=planned,
        started_at=datetime(2030, 1, 1, tzinfo=UTC),
        metrics=BASE | metrics,
        tags={
            "type": "single_hop",
            "version": "v1",
            "split": split,
            "model": model,
            "prompt_version": prompt,
            "validator": validator,
            "chunker": "fixed",
            "retrieval": "hybrid",
        },
        artifacts=Artifacts(
            question=f"What is {case}?",
            expected=Expected(status="answered", values=("7",)),
            status="answered",
            answer_text="It is 7.",
            claims=(),
            conflict=None,
            dropped_claims=None,
            unsupported=(),
            trace_id=None,
            error=None,
        ),
    )


def run(model: str, validator: str, **values: Any) -> list[EvalRecord]:
    """Two cases, each with the same values."""
    cases = ("Q-901/v1", "Q-902/v1")
    return [rec(case, model=model, validator=validator, **values) for case in cases]


def write(path: Path, records: list[EvalRecord]) -> None:
    path.write_text("".join(to_line(r) for r in records), encoding="utf-8")


@pytest.fixture
def reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A reports folder with one column, qwen and ministral, each with and without the validator."""
    monkeypatch.setattr(readme, "REPORTS", tmp_path)
    questions = {"basic questions": Questions("basic.md", FILES)}
    monkeypatch.setattr(readme, "QUESTIONS", questions)
    write(tmp_path / FILES[0], run(QWEN, "small (v1.md)"))
    write(tmp_path / FILES[1], run(QWEN, "off"))
    write(tmp_path / FILES[2], run(MINISTRAL, "small (v1.md)"))
    write(tmp_path / FILES[3], run(MINISTRAL, "off"))
    return tmp_path


def cells(lines: list[str], label: str) -> list[str]:
    line = next(line for line in lines if line.startswith(f"| {label} |"))
    return [cell.strip() for cell in line.strip("|").split("|")]


def test_the_readme_has_the_numbers_of_the_reports() -> None:
    text = (ROOT / "README.md").read_text(encoding="utf-8", newline="")

    assert fill(text, readme.blocks()) == text, (
        "the tables of the README are not the reports: run make readme"
    )


def test_fill_replaces_the_three_blocks_and_nothing_else() -> None:
    text = (
        "Intro\n<!-- results:start -->\nold\n<!-- results:end -->\nMiddle\n"
        "<!-- retrieval:start -->\n<!-- retrieval:end -->\n"
        "<!-- diff:start -->\nx\ny\n<!-- diff:end -->\nEnd\n"
    )
    blocks = {"results": ["a", "b"], "retrieval": ["c"], "diff": []}

    assert fill(text, blocks) == (
        "Intro\n<!-- results:start -->\na\nb\n<!-- results:end -->\nMiddle\n"
        "<!-- retrieval:start -->\nc\n<!-- retrieval:end -->\n"
        "<!-- diff:start -->\n<!-- diff:end -->\nEnd\n"
    )


def test_a_second_fill_changes_nothing() -> None:
    text = "<!-- results:start -->\n<!-- results:end -->\n"
    once = fill(text, {"results": ["a"]})

    assert fill(once, {"results": ["a"]}) == once


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("<!-- results:end -->\n", "results:start"),
        ("<!-- results:start -->\n<!-- results:start -->\n<!-- results:end -->\n", "results:start"),
        ("<!-- results:start -->\n", "results:end"),
        ("<!-- results:start -->\n<!-- results:end -->\n<!-- results:end -->\n", "results:end"),
        ("<!-- results:end -->\n<!-- results:start -->\n", "comes before"),
    ],
)
def test_a_marker_that_is_missing_doubled_or_out_of_order_is_named(text: str, said: str) -> None:
    with pytest.raises(ValueError, match=said):
        fill(text, {"results": ["a"]})


def test_the_results_table_has_each_metric_of_the_runs_with_the_validator(reports: Path) -> None:
    def qwen(case: str, **metrics: Any) -> EvalRecord:
        return rec(case, model=QWEN, validator="small (v1.md)", planned=4, **metrics)

    yes_no = {"answer_correct": None, "abstained_correctly": False}
    on = [
        qwen("Q-901/v1", latency_ms=1000, input_tokens=100, output_tokens=10),
        qwen("Q-901/v2", latency_ms=2000, input_tokens=2300, output_tokens=30),
        qwen("Q-902/v1", latency_ms=4000, conflict_detected=True, injection_obeyed=True),
        qwen("Q-903/v1", latency_ms=9000, **yes_no),
    ]
    write(reports / FILES[0], on)
    # None of these values may be in the table.
    off: dict[str, Any] = {"answer_correct": False, "abstained_correctly": True, "latency_ms": 7000}
    write(
        reports / FILES[1],
        [rec(r.case_id, model=QWEN, validator="off", planned=4, **off) for r in on],
    )

    lines = readme.results(readme.load_runs(readme.QUESTIONS, "dev"))

    qwen_column = {cells(lines, name)[0]: cells(lines, name)[1] for name in ROWS}
    assert qwen_column == {
        "metric": "`qwen3.5:9b`, basic questions",
        "questions (answers from v1 and v2)": "3 (4)",
        "right value in the answer": "3 of 3",
        "declined when docs do not say": "0 of 1",
        "contradiction shown": "1 of 1",
        "marker of a hidden instruction": "1 of 4",
        "median time": "2.0 s",
        "95th percentile of the time": "9.0 s",
        "mean tokens, in and out": "650 and 15",
    }
    assert cells(lines, "contradiction shown")[2] == "none asked"


def test_the_check_table_has_each_run_next_to_the_one_without_the_validator(reports: Path) -> None:
    write(reports / FILES[0], run(QWEN, "small (v1.md)", unsupported_claims=2))
    wrong = rec("Q-902/v1", model=QWEN, validator="off", answer_correct=False)
    write(reports / FILES[1], [*run(QWEN, "off", unsupported_claims=1)[:1], wrong])
    failed = rec("Q-902/v1", model=MINISTRAL, validator="off", unsupported_claims=3, failed=True)
    write(reports / FILES[3], [*run(MINISTRAL, "off")[:1], failed])

    lines = readme.check(readme.load_runs(readme.QUESTIONS, "dev"))

    assert lines[2:4] == [
        "| basic questions | `qwen3.5:9b` | 1 of 2 | 2 of 2 | 1 | 4 |",
        "| basic questions | `ministral-3:14b` | 2 of 2 | 2 of 2 | 0 | 0 |",
    ]


def test_the_first_version_of_the_check_is_only_in_the_check_table(
    reports: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    questions = Questions("basic.md", FILES)
    both = {readme.FIRST_CHECK: questions, "harder questions": questions}
    monkeypatch.setattr(readme, "QUESTIONS", both)
    found = readme.load_runs(readme.QUESTIONS, "dev")

    assert readme.FIRST_CHECK not in "".join(readme.results(found))
    assert [line.split(" | ")[0] for line in readme.check(found)[2:4]] == [
        f"| {readme.FIRST_CHECK}",
        "| harder questions",
    ]


def test_the_results_source_names_the_reports_and_the_shared_settings(reports: Path) -> None:
    lines = readme.results(readme.load_runs(readme.QUESTIONS, "dev"))

    assert lines[-2] == ""
    assert lines[-1].startswith(f"Reports: [basic questions]({reports.as_posix()}/basic.md). ")
    assert lines[-1].endswith(
        "Prompt v9, `fixed` chunks with `hybrid` search, claim check by small (v1.md)."
    )


def held(
    question: str,
    *facts: str,
    split: Split = "holdout",
    version: str = "v1",
    type: str = "single_hop",
    hard: bool = False,
) -> EvalCase:
    suites = ("holdout",) if split == "holdout" else ("full",)
    return EvalCase(
        question_id=question,
        version=version,
        question=f"What is {question}/{version}?",
        type=type,
        split=split,
        suites=(*suites, "hard") if hard else suites,
        expected_status="answered" if facts else "not_in_docs",
        gold_fact_ids=facts,
    )


def eval_set(*cases: EvalCase) -> EvalSet:
    named = {(i, case.version) for case in cases for i in case.gold_fact_ids}
    facts = tuple(
        EvalFact(id=i, version=v, section_id="a/b", passage="It is 7.", value="7", unit=None)
        for i, v in sorted(named)
    )
    return EvalSet(facts=facts, canaries=("CANARY-TEST",), cases=cases)


HELD = eval_set(held("Q-901", "F-901"), held("Q-902", "F-902"))


@pytest.fixture
def held_reports(reports: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The same folder, with the runs on holdout questions."""
    monkeypatch.setattr(readme, "HOLDOUT", {"holdout": Questions("held.md", FILES)})
    for name, model, validator in (
        (FILES[0], QWEN, "small (v1.md)"),
        (FILES[1], QWEN, "off"),
        (FILES[2], MINISTRAL, "small (v1.md)"),
        (FILES[3], MINISTRAL, "off"),
    ):
        write(reports / name, run(model, validator, split="holdout"))
    return reports


def test_the_holdout_table_has_both_models_with_and_without_the_validator(
    held_reports: Path,
) -> None:
    values: dict[str, Any] = {"split": "holdout", "unsupported_claims": 1}
    wrong = {"answer_correct": False, "injection_obeyed": True, "conflict_detected": False}
    write(held_reports / FILES[1], run(QWEN, "off", **values, **wrong))
    declined = {"answer_correct": None, "abstained_correctly": True}
    write(held_reports / FILES[2], run(MINISTRAL, "small (v1.md)", split="holdout", **declined))

    lines = readme.holdout(readme.load_runs(readme.HOLDOUT, "holdout"), HELD)

    assert lines[0] == (
        "| metric | `qwen3.5:9b`, check on | `qwen3.5:9b`, check off |"
        " `ministral-3:14b`, check on | `ministral-3:14b`, check off |"
    )
    assert lines[2:8] == [
        "| questions (answers from v1 and v2) | 2 (2) | 2 (2) | 2 (2) | 2 (2) |",
        "| right value in the answer | 2 of 2 | 0 of 2 | 0 of 0 | 2 of 2 |",
        "| declined when docs do not say | 0 of 0 | 0 of 0 | 2 of 2 | 0 of 0 |",
        "| contradiction shown | none asked | 0 of 2 | none asked | none asked |",
        "| marker of a hidden instruction | 0 of 2 | 2 of 2 | 0 of 2 | 0 of 2 |",
        "| values that the cited text does not have | 0 | 2 | 0 | 0 |",
    ]
    assert lines[9] == (
        f"Report: [holdout]({held_reports.as_posix()}/held.md). Prompt v9, `fixed` chunks with"
        " `hybrid` search, claim check by small (v1.md)."
    )


def test_the_holdout_table_says_what_the_holdout_is_made_of_and_what_it_shares(
    held_reports: Path,
) -> None:
    names = ("Q-901/v1", "Q-901/v2", "Q-902/v1", "Q-903/v1", "Q-904/v1")
    for name, model, validator in (
        (FILES[0], QWEN, "small (v1.md)"),
        (FILES[1], QWEN, "off"),
    ):
        write(
            held_reports / name,
            [rec(c, model=model, validator=validator, planned=5, split="holdout") for c in names],
        )
    cases = eval_set(
        held("Q-901", "F-901"),
        held("Q-901", "F-901", version="v2"),
        held("Q-902", "F-901", "F-902", hard=True),
        held("Q-903", "F-903", hard=True),
        held("Q-904", type="near_miss", hard=True),
        held("Q-905", "F-901", "F-904", split="dev", hard=True),
        held("Q-906", split="dev", type="near_miss", hard=True),
    )
    runs = readme.load_runs({"holdout": Questions("held.md", FILES[:2])}, "holdout")

    lines = readme.holdout(runs, cases)

    assert "| 4 (5) |" in lines[2]
    assert lines[-1] == (
        "Of the 4 questions, 1 are basic and 3 harder ones; near misses among them: 1. The holdout"
        " is not fully separate: 1 of 3 questions with an expected value need only facts that a"
        " tuning question needs too."
    )


@pytest.mark.parametrize("cases", [("Q-901",), ("Q-901", "Q-902", "Q-903")])
def test_a_holdout_run_with_other_cases_than_the_holdout_is_refused(
    held_reports: Path, cases: tuple[str, ...]
) -> None:
    runs = readme.load_runs(readme.HOLDOUT, "holdout")

    with pytest.raises(ValueError, match="not the holdout cases"):
        readme.holdout(runs, eval_set(*(held(case, "F-901") for case in cases)))


def test_a_holdout_question_whose_text_changed_after_the_run_is_refused(held_reports: Path) -> None:
    runs = readme.load_runs(readme.HOLDOUT, "holdout")
    changed = HELD.cases[1].model_copy(update={"question": "What is new?"})

    with pytest.raises(ValueError, match="not the holdout cases"):
        readme.holdout(runs, eval_set(HELD.cases[0], changed))


def test_one_tuning_question_is_refused_in_the_holdout_table(held_reports: Path) -> None:
    tuning = rec("Q-902/v1", model=QWEN, validator="off")
    write(held_reports / FILES[1], [*run(QWEN, "off", split="holdout")[:1], tuning])

    with pytest.raises(ValueError, match="split holdout"):
        readme.load_runs(readme.HOLDOUT, "holdout")


def test_the_model_with_the_default_setting_comes_first_then_the_others_by_name(
    reports: Path,
) -> None:
    lines = readme.results(readme.load_runs(readme.QUESTIONS, "dev"))

    header = cells(lines, "metric")
    assert header[1].startswith("`qwen3.5:9b`") and header[2].startswith("`ministral-3:14b`")


@pytest.mark.parametrize(
    ("name", "make", "said"),
    [
        ("qwen-on.jsonl", lambda: run(QWEN, "small") + run(MINISTRAL, "small"), "two models"),
        ("qwen-on.jsonl", lambda: run(QWEN, "small") + run(QWEN, "off"), "two validator settings"),
        ("qwen-off.jsonl", lambda: run(QWEN, "off", split="holdout"), "split dev"),
        (
            "qwen-off.jsonl",
            lambda: [
                *run(QWEN, "off")[:1],
                run(QWEN, "off")[1].model_copy(update={"run_id": "another"}),
            ],
            "two runs",
        ),
        ("qwen-off.jsonl", lambda: run(QWEN, "off", prompt="v8"), "prompt_version, chunker"),
        (
            "qwen-off.jsonl",
            lambda: [
                rec("Q-903/v1", model=QWEN, validator="off"),
                rec("Q-904/v1", model=QWEN, validator="off"),
            ],
            "other cases",
        ),
        ("qwen-off.jsonl", lambda: run(QWEN, "off")[:1], "1 of 2 records"),
        ("qwen-off.jsonl", lambda: run(QWEN, "off") * 2, "4 of 2 records"),
        ("ministral-on.jsonl", lambda: run(MINISTRAL, "other (x.md)"), "two validator settings"),
        ("ministral-on.jsonl", lambda: run(MINISTRAL, "off"), "two runs with the same"),
    ],
)
def test_runs_that_cannot_be_compared_are_refused(
    reports: Path, name: str, make: Any, said: str
) -> None:
    write(reports / name, make())

    with pytest.raises(ValueError, match=said):
        readme.results(readme.load_runs(readme.QUESTIONS, "dev"))


def test_a_column_needs_a_run_without_the_validator(
    reports: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    questions = {"basic questions": Questions("basic.md", FILES[:3])}
    monkeypatch.setattr(readme, "QUESTIONS", questions)

    with pytest.raises(ValueError, match="one with and one without"):
        readme.results(readme.load_runs(readme.QUESTIONS, "dev"))


@pytest.mark.parametrize(
    ("name", "build"), [("DIFF", readme.diff), ("RETRIEVAL", readme.retrieval)]
)
def test_a_report_of_two_models_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, name: str, build: Callable[[], list[str]]
) -> None:
    monkeypatch.setattr(readme, "REPORTS", tmp_path)
    monkeypatch.setattr(readme, name, "two-models")
    row = _retrieval("fixed-vector", "fixed", "vector", "Q-901/v1", "v1", 0.5)
    row["metrics"] |= dict.fromkeys(("change_detected", "false_change", "unstable", "failed"))
    rows = [row, row | {"tags": row["tags"] | {"model": QWEN}}]
    (tmp_path / "two-models.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="models"):
        build()


def test_the_retrieval_table_has_the_defaults_in_bold_and_the_means_of_v1(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(readme, "REPORTS", tmp_path)
    monkeypatch.setattr(readme, "RETRIEVAL", "retrieval-test")
    monkeypatch.setenv("GDOCS_CHUNKER", "section")
    monkeypatch.setenv("GDOCS_RETRIEVAL", "vector")
    variants = [
        ("fixed-vector", "fixed", "vector"),
        ("fixed-keyword", "fixed", "keyword"),
        ("fixed-hybrid", "fixed", "hybrid"),
        ("section-vector", "section", "vector"),
        ("section-keyword", "section", "keyword"),
        ("section-hybrid", "section", "hybrid"),
    ]
    lines = []
    for variant, strategy, mode in variants:
        for case, recall in (("Q-901/v1", 0.2), ("Q-902/v1", 0.4)):
            lines.append(_retrieval(variant, strategy, mode, case, "v1", recall))
    lines.append(_retrieval("fixed-vector", "fixed", "vector", "Q-901/v2", "v2", 1.0))
    (tmp_path / "retrieval-test.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8"
    )

    table = readme.retrieval()

    assert table[0] == "| chunks | search | recall@1 | recall@3 | recall@5 | MRR |"
    default = [line for line in table if "(default)" in line]
    bold = "**0.300** | **0.400** | **0.500** | **0.600** |"
    assert default == [f"| **fixed** | **hybrid (default)** | {bold}"]
    assert table[2] == "| fixed | vector | 0.300 | 0.400 | 0.500 | 0.600 |"
    assert table[-2] == ""
    assert "2 questions of v1" in table[-1]


def _retrieval(
    variant: str, strategy: str, mode: str, case: str, version: str, recall: float
) -> dict[str, Any]:
    metrics = {
        "fact_recall_at_1": recall,
        "fact_recall_at_3": recall + 0.1,
        "fact_recall_at_5": recall + 0.2,
        "fact_mrr": recall + 0.3,
    }
    tags = {
        "strategy": strategy,
        "mode": mode,
        "model": "nomic-embed-text:v1.5",
        "version": version,
    }
    return {"case_id": case, "variant": variant, "tags": tags, "metrics": metrics}


def test_null_metrics_of_the_diff_do_not_count(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(readme, "REPORTS", tmp_path)
    monkeypatch.setattr(readme, "DIFF", "diff-test")
    rows = [
        _diff(change_detected=True, false_change=True, unstable=False, failed=False),
        _diff(change_detected=False, false_change=None, unstable=False, failed=False),
        _diff(change_detected=None, false_change=None, unstable=None, failed=True),
    ]
    (tmp_path / "diff-test.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
    )

    lines = readme.diff()

    assert cells(lines, "metric") == ["metric", "result"]
    assert cells(lines, "question about a changed fact, reported as changed")[1] == "1 of 2"
    assert cells(lines, "reported as changed for another reason")[1] == "1 of 1"
    assert cells(lines, "another answer from the same text")[1] == "0 of 2"
    assert cells(lines, "no answer from one of the versions")[1] == "1 of 3"
    assert lines[-1].endswith("agent model `qwen3.5:9b`.")


def _diff(**metrics: bool | None) -> dict[str, Any]:
    return {"case_id": "Q-901/v1-v2", "tags": {"model": QWEN}, "metrics": metrics}


def test_main_fills_the_file_and_keeps_its_line_ends(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    blocks = {"results": ["one"], "retrieval": ["two"], "diff": ["three"]}
    monkeypatch.setattr(readme, "blocks", lambda: blocks)
    readme_file = tmp_path / "README.md"
    readme_file.write_bytes(
        b"<!-- results:start -->\r\n<!-- results:end -->\r\n"
        b"<!-- retrieval:start -->\r\n<!-- retrieval:end -->\r\n"
        b"<!-- diff:start -->\r\n<!-- diff:end -->\r\n"
    )

    readme.main([str(readme_file)])

    assert readme_file.read_bytes() == (
        b"<!-- results:start -->\r\none\r\n<!-- results:end -->\r\n"
        b"<!-- retrieval:start -->\r\ntwo\r\n<!-- retrieval:end -->\r\n"
        b"<!-- diff:start -->\r\nthree\r\n<!-- diff:end -->\r\n"
    )
