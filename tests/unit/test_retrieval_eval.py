"""Ranks, metrics, records and the report, with made-up chunks and cases."""

import json
import random
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker, ValidationError

from grounded_docs.domain.document import Chunk, SearchMode, Strategy
from grounded_docs.evals.retrieval import (
    CONFIGURATIONS,
    CaseResult,
    Configuration,
    RetrievalCase,
    evaluate,
    holds,
    interval,
    metrics,
    record,
    report,
)
from tools.corpus.retrieval_eval import write_reports

SCHEMA = Path(__file__).resolve().parents[2] / "schemas" / "eval-results-v1.schema.json"

# jsonschema checks "date-time" only with an extra package, so the test brings its own check.
FORMATS = FormatChecker()


@FORMATS.checks("date-time", raises=ValueError)
def _is_date_time(value: object) -> bool:
    return not isinstance(value, str) or datetime.fromisoformat(value).tzinfo is not None


def chunk(n: int, text: str, section: str = "other", *, hidden: bool = False) -> Chunk:
    return Chunk(
        id=f"c{n}",
        doc_version="v1",
        section_id=section,
        heading_path=("Made up",),
        page_start=1,
        page_end=1,
        strategy="fixed",
        text=text,
        hidden_suspect=hidden,
    )


def case(
    question_id: str = "Q-901",
    *,
    version: str = "v1",
    type: str = "single_hop",
    passages: dict[str, str] | None = None,
    sections: tuple[str, ...] = ("faq",),
) -> RetrievalCase:
    return RetrievalCase(
        question_id=question_id,
        version=version,
        question=f"What is {question_id}?",
        type=type,
        passages=passages or {"F-901": "alpha fact."},
        sections=sections,
    )


def test_a_passage_is_held_between_whitespace_or_the_ends() -> None:
    assert holds("x | 1", "x | 1")
    assert holds("head\nx |\t1\ny | 2", "x | 1")
    assert not holds("x | 10", "x | 1")
    assert not holds("ax | 1", "x | 1")


def test_ranks_and_metrics_of_two_facts_with_one_missing() -> None:
    two = case(passages={"F-901": "alpha fact.", "F-902": "beta fact."})
    ranked = [
        chunk(1, "nothing"),
        chunk(2, "An alpha\nfact. More.", "faq/first"),
        chunk(3, "alpha fact.", "faq"),
    ]

    result = evaluate(two, "fixed", "vector", ranked)

    assert result.fact_ranks == {"F-901": 2, "F-902": None}
    assert result.section_ranks == {"faq": 2}
    assert metrics(result) == {
        "fact_recall_at_1": 0.0,
        "fact_recall_at_3": 0.5,
        "fact_recall_at_5": 0.5,
        "fact_mrr": 0.5,
        "fact_recall_in_2000_chars": 0.5,
        "fact_recall_in_3000_chars": 0.5,
        "section_recall_at_1": 0.0,
        "section_recall_at_3": 1.0,
        "section_recall_at_5": 1.0,
        "section_mrr": 0.5,
        "context_chars_at_5": len("nothing") + len("An alpha\nfact. More.") + len("alpha fact."),
    }


def test_the_cutoffs_and_the_first_five_chunks() -> None:
    ranked = [chunk(n, "nothing") for n in range(1, 7)]
    ranked[3] = chunk(4, "alpha fact.")  # in the first 5, not in the first 3
    ranked[5] = chunk(6, "beta fact.")  # in neither
    result = evaluate(
        case(passages={"F-901": "alpha fact.", "F-902": "beta fact."}), "fixed", "vector", ranked
    )

    assert result.first_ids == ("c1", "c2", "c3", "c4", "c5")
    assert result.first_chars == 4 * len("nothing") + len("alpha fact.")
    scores = metrics(result)
    assert (scores["fact_recall_at_3"], scores["fact_recall_at_5"]) == (0.0, 0.5)
    assert scores["fact_mrr"] == 0.25


def test_recall_within_a_number_of_characters() -> None:
    two = case(passages={"F-901": "alpha fact.", "F-902": "beta fact."})
    ranked = [chunk(1, "x" * 1000, hidden=True), chunk(2, "alpha fact.".rjust(1000)),
              chunk(3, "beta fact.".rjust(1001))]  # fmt: skip

    result = evaluate(two, "fixed", "vector", ranked)

    assert result.fact_chars == {"F-901": 2000, "F-902": 3001}
    scores = metrics(result)
    assert scores["fact_recall_in_2000_chars"] == 0.5
    assert scores["fact_recall_in_3000_chars"] == 0.5
    assert scores["fact_recall_at_3"] == 1.0


def test_no_hit_scores_zero() -> None:
    result = evaluate(case(), "fixed", "vector", [chunk(1, "nothing")])
    scores = metrics(result)
    assert result.fact_ranks == {"F-901": None}
    assert result.section_ranks == {"faq": None}
    assert {v for k, v in scores.items() if k != "context_chars_at_5"} == {0.0}


def test_a_hidden_chunk_is_no_hit_but_keeps_its_place() -> None:
    ranked = [chunk(1, "alpha fact.", "faq", hidden=True), chunk(2, "alpha fact.", "faq")]

    result = evaluate(case(), "fixed", "vector", ranked)

    assert result.fact_ranks == {"F-901": 2}
    assert result.section_ranks == {"faq": 2}
    assert result.first_ids == ("c1", "c2")


def test_a_sibling_with_the_same_first_letters_is_not_the_section() -> None:
    ranked = [chunk(1, "x", "faq-more"), chunk(2, "x", "faq-more/a"), chunk(3, "x", "faq/a/b")]
    assert evaluate(case(), "fixed", "vector", ranked).section_ranks == {"faq": 3}


def made_result(
    question_id: str,
    version: str,
    strategy: Strategy,
    mode: SearchMode,
    ranks: tuple[int | None, ...],
    *,
    type: str = "single_hop",
    section_rank: int = 1,
    chunk_chars: int = 400,
) -> CaseResult:
    """As if every chunk had `chunk_chars` characters."""
    fact_ranks = {f"F-{question_id[-1]}{n}": rank for n, rank in enumerate(ranks)}
    return CaseResult(
        case=case(question_id, version=version, type=type, passages=dict.fromkeys(fact_ranks, "x")),
        strategy=strategy,
        mode=mode,
        fact_ranks=fact_ranks,
        fact_chars={i: None if r is None else r * chunk_chars for i, r in fact_ranks.items()},
        section_ranks={"faq": section_rank},
        first_ids=("c1", "c2"),
        first_chars=5 * chunk_chars,
    )


# The ranks of Q-901's fact and of Q-902's two facts. No two configurations have the same mean MRR,
# so a value under the wrong name shows.
Ranks = tuple[int | None, int | None, int | None]
MADE: dict[str, dict[Configuration, Ranks]] = {
    "v1": {
        ("fixed", "vector"): (1, 4, None),
        ("fixed", "keyword"): (None, 6, None),
        ("fixed", "hybrid"): (1, 2, 3),
        ("section", "vector"): (3, 1, 9),
        ("section", "keyword"): (4, None, None),
        ("section", "hybrid"): (1, 1, 4),
    },
    "v2": {
        ("fixed", "vector"): (2, 5, 1),
        ("fixed", "keyword"): (10, 3, None),
        ("fixed", "hybrid"): (5, 2, 4),
        ("section", "vector"): (None, 4, 5),
        ("section", "keyword"): (1, 3, 7),
        ("section", "hybrid"): (8, None, 1),
    },
}


def made_run() -> list[CaseResult]:
    results = []
    for version, configurations in MADE.items():
        for (strategy, mode), (one, two, three) in configurations.items():
            chars = 400 if strategy == "fixed" else 600
            results += [
                made_result("Q-901", version, strategy, mode, (one,), chunk_chars=chars),
                made_result(
                    "Q-902", version, strategy, mode, (two, three),
                    type="multi_hop", section_rank=2 if version == "v1" else 6, chunk_chars=chars,
                ),
            ]  # fmt: skip
    return results


def make_report(results: list[CaseResult]) -> str:
    return report(results, run_id="retrieval-2026-01-02-abc", git_sha="abc", model="some-model")


def part(text: str, heading: str) -> list[str]:
    """The lines under a heading, up to the next one."""
    lines = text.splitlines()
    start = lines.index(f"## {heading}") + 1
    end = next((n for n in range(start, len(lines)) if lines[n].startswith("## ")), len(lines))
    return [line for line in lines[start:end] if line]


def table(text: str, heading: str) -> dict[str, dict[str, str]]:
    """Its cells by the first cell of the row and the header of the column."""
    rows = [
        [cell.strip() for cell in line.strip("|").split("|")]
        for line in part(text, heading)
        if line.startswith("|")
    ]
    return {row[0]: dict(zip(rows[0][1:], row[1:], strict=True)) for row in rows[2:]}


def test_report_header() -> None:
    text = make_report(made_run())
    for expected in (
        "- Run: `retrieval-2026-01-02-abc`",
        "- Commit: `abc`",
        "- Embedding model: `some-model`",
        "- RRF constant: 60",
        "- v1: 2 questions, 3 gold facts",
        "- v2: 2 questions, 3 gold facts",
        "Holdout questions are not used.",
    ):
        assert expected in text.splitlines()


def test_report_scores_are_under_their_version_and_name() -> None:
    text = make_report(made_run())

    facts = table(text, "Gold facts found, v1")
    assert list(facts) == [f"{strategy}-{mode}" for strategy, mode in CONFIGURATIONS]
    # Q-901 at rank 1; Q-902 has one of two facts, at rank 4.
    assert facts["fixed-vector"] == {
        "fact recall@1": "0.500",
        "fact recall@3": "0.500",
        "fact recall@5": "0.750",
        "fact MRR": "0.625",
    }
    assert facts["section-hybrid"]["fact recall@1"] == "0.750"
    # Q-901 at rank 2; Q-902 has its facts at ranks 5 and 1.
    assert table(text, "Gold facts found, v2")["fixed-vector"] == {
        "fact recall@1": "0.250",
        "fact recall@3": "0.750",
        "fact recall@5": "1.000",
        "fact MRR": "0.750",
    }
    for version in MADE:
        found = table(text, f"Gold facts found, {version}")
        assert len({row["fact MRR"] for row in found.values()}) == len(CONFIGURATIONS)

    assert table(text, "Gold sections found, v1")["fixed-vector"] == {
        "section recall@1": "0.500",
        "section recall@3": "1.000",
        "section recall@5": "1.000",
        "section MRR": "0.750",
    }
    assert table(text, "Gold sections found, v2")["fixed-vector"]["section recall@5"] == "0.500"


def test_report_compares_the_same_amount_of_text() -> None:
    text = make_report(made_run())
    characters = "mean characters in the first 5 chunks"
    small, large = "fact recall in 2,000 characters", "fact recall in 3,000 characters"

    context = table(text, "Gold facts found for the same amount of text, v1")
    # Chunks of 400: 5 and 7 of them fit. Chunks of 600: 3 and 5.
    assert context["fixed-keyword"] == {characters: "2,000", small: "0.000", large: "0.250"}
    assert context["section-hybrid"] == {characters: "3,000", small: "0.750", large: "1.000"}
    context = table(text, "Gold facts found for the same amount of text, v2")
    assert context["fixed-vector"] == {characters: "2,000", small: "1.000", large: "1.000"}
    assert context["section-vector"] == {characters: "3,000", small: "0.000", large: "0.500"}


def test_report_differences_are_between_the_named_configurations() -> None:
    text = make_report(made_run())
    for version in MADE:
        means = table(text, f"Gold facts found, {version}")
        means_by_text = table(text, f"Gold facts found for the same amount of text, {version}")
        differences = table(text, f"Paired differences, {version}")
        assert len(differences) == 7
        for title, row in differences.items():
            shared, names = title.split(": ")
            first, second = (
                f"{shared}-{name}" if shared in ("fixed", "section") else f"{name}-{shared}"
                for name in names.split(" minus ")
            )
            assert list(row) == ["fact recall@5", "fact recall in 2,000 characters", "fact MRR"]
            for column, cell in row.items():
                source = means_by_text if "characters" in column else means
                expected = float(source[first][column]) - float(source[second][column])
                assert float(cell.split()[0]) == pytest.approx(expected, abs=0.0011), title

    row = table(text, "Paired differences, v1")["fixed: hybrid minus vector"]
    # Q-901 has the same scores in both; Q-902 has recall 1 and 1/2, MRR 1/2 and 1/4.
    assert row["fact recall@5"] == "+0.250 (+0.000 to +0.500), 1 up, 0 down"
    assert row["fact MRR"] == "+0.125 (+0.000 to +0.250), 1 up, 0 down"
    row = table(text, "Paired differences, v1")["vector: section minus fixed"]
    # Q-901 has MRR 1/3 and 1; Q-902 has 1 and 1/4.
    assert row["fact MRR"] == "+0.042 (-0.667 to +0.750), 1 up, 1 down"
    assert row["fact recall@5"] == "+0.000 (+0.000 to +0.000), 0 up, 0 down"


def test_report_by_type_and_missed_facts() -> None:
    text = make_report(made_run())

    by_type = table(text, "Fact recall@5 by question type, v1")
    assert by_type["fixed-vector"] == {"multi_hop (1)": "0.500", "single_hop (1)": "1.000"}
    by_type = table(text, "Fact recall@5 by question type, v2")
    assert by_type["section-vector"] == {"multi_hop (1)": "1.000", "single_hop (1)": "0.000"}

    missed = part(text, "Gold facts not in the first 5 chunks, v1")
    assert "- fixed-vector: Q-902: F-21" in missed
    assert "- fixed-keyword: Q-901: F-10; Q-902: F-20, F-21" in missed
    assert "- fixed-hybrid: none" in missed
    missed = part(text, "Gold facts not in the first 5 chunks, v2")
    assert "- section-hybrid: Q-901: F-10; Q-902: F-20" in missed

    assert part(text, "How to read it")


def test_report_does_not_depend_on_the_order_of_its_input() -> None:
    results = made_run()
    shuffled = results[:]
    random.Random(1).shuffle(shuffled)
    assert shuffled != results
    assert make_report(shuffled) == make_report(results)


def test_interval() -> None:
    low, high = interval([0.0, 1.0] * 20)
    # The mean of 40 draws has a standard error of 0.079, and 1.96 of them are 0.155.
    assert low == pytest.approx(0.35, abs=0.01)
    assert high == pytest.approx(0.65, abs=0.01)
    assert interval([0.25] * 10) == (0.25, 0.25)


def validator() -> Draft202012Validator:
    schema = json.loads(SCHEMA.read_text(encoding="utf-8"))
    return Draft202012Validator(schema, format_checker=FORMATS)


def made_record() -> dict[str, Any]:
    result = made_result("Q-902", "v2", "section", "keyword", (7, None), type="multi_hop")
    return record(
        result,
        run_id="retrieval-2026-01-02-abc",
        git_sha="abc",
        started_at="2026-01-02T03:04:05+01:00",
        model="some-model",
    )


def test_a_record_follows_the_schema() -> None:
    made = made_record()

    validator().validate(made)

    assert (made["suite"], made["variant"], made["case_id"], made["trial"]) == (
        "retrieval",
        "section-keyword",
        "Q-902/v2",
        0,
    )
    assert made["tags"] == {
        "type": "multi_hop",
        "version": "v2",
        "strategy": "section",
        "mode": "keyword",
        "model": "some-model",
        "split": "dev",
    }
    assert made["artifacts"] == {
        "question": "What is Q-902?",
        "first_chunk_ids": ["c1", "c2"],
        "missed_fact_ids": ["F-20", "F-21"],
    }
    assert made["metrics"]["fact_mrr"] == 1 / 7


def test_a_fact_at_rank_five_is_not_missed() -> None:
    result = made_result("Q-902", "v1", "fixed", "vector", (5, 6))
    made = record(result, run_id="r", git_sha="abc", started_at="", model="some-model")
    assert made["artifacts"]["missed_fact_ids"] == ["F-21"]
    assert made["metrics"]["fact_recall_at_5"] == 0.5


def test_the_format_check_is_active() -> None:
    with pytest.raises(ValidationError, match="date-time"):
        validator().validate(made_record() | {"started_at": "yesterday"})


def test_the_two_report_files(tmp_path: Path) -> None:
    out = tmp_path / "eval" / "reports"

    markdown, jsonl = write_reports(
        made_run()[::-1],
        out,
        day="2026-01-02",
        sha="abc-dirty",
        started_at="2026-01-02T03:04:05+01:00",
        model="some-model",
    )

    assert markdown == out / "retrieval-2026-01-02-abc-dirty.md"
    assert jsonl == out / "retrieval-2026-01-02-abc-dirty.jsonl"
    assert "retrieval-2026-01-02-abc-dirty" in markdown.read_text(encoding="utf-8")
    records = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines()]
    assert len(records) == len(made_run())
    assert [r["case_id"] for r in records[:2]] == ["Q-901/v1", "Q-902/v1"]
    assert list(dict.fromkeys(r["variant"] for r in records)) == [
        f"{strategy}-{mode}" for strategy, mode in CONFIGURATIONS
    ]
    assert len({(r["variant"], r["case_id"], r["trial"]) for r in records}) == len(records)
    for made in records:
        validator().validate(made)
