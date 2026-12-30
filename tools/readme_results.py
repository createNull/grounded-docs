"""Fills the tables of README.md from the eval reports that it names.

The reports are chosen by a person, because a new run is not always one to publish. The numbers
come from their results files, which are committed, and nothing is typed by hand.

Usage: make readme   (or uv run python -m tools.readme_results [README])
"""

import argparse
import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from grounded_docs.config import AgentSettings, RetrievalSettings
from grounded_docs.evals.cases import EvalSet, choose_cases, load_cases
from grounded_docs.evals.markdown import table
from grounded_docs.evals.report import count, nearest_rank
from grounded_docs.evals.results import EvalRecord, read_records
from tools.corpus.eval_cases import EVAL_CASES_PATH

REPORTS = Path("eval/reports")
DEFAULT_MODEL: str = AgentSettings.model_fields["agent_model"].default
SHORT_NAMES = {
    "qwen3.5:9b-q4_K_M": "qwen3.5:9b",
    "ministral-3:14b-instruct-2512-q4_K_M": "ministral-3:14b",
}
OFF = "off"
CONFIGURATION = ("prompt_version", "chunker", "retrieval")


class Questions(NamedTuple):
    report: str
    files: tuple[str, ...]  # results files of the report, with and without the validator


FIRST_CHECK = "harder questions, first version of the check"
# The questions of each column: a label, the report, and its results files.
QUESTIONS: dict[str, Questions] = {
    "basic questions": Questions(
        "full-2026-12-26-93a7ced.md",
        (
            "full-2026-12-26-93a7ced-qwen3.5-9b-baseline.jsonl",
            "full-2026-12-26-93a7ced-qwen3.5-9b-validator-off.jsonl",
            "full-2026-12-26-93a7ced-ministral-3-14b-baseline.jsonl",
            "full-2026-12-26-93a7ced-ministral-3-14b-validator-off.jsonl",
        ),
    ),
    # Only in the table of the claim check: these questions are the reason that it was changed.
    FIRST_CHECK: Questions(
        "hard-2026-12-29-ce7b956.md",
        (
            "hard-2026-12-29-ce7b956-qwen3.5-9b-baseline.jsonl",
            "hard-2026-12-29-ce7b956-ministral-3-14b-baseline.jsonl",
            "hard-2026-12-29-ce7b956-qwen3.5-9b-validator-off.jsonl",
            "hard-2026-12-29-ce7b956-ministral-3-14b-validator-off.jsonl",
        ),
    ),
    "harder questions": Questions(
        "hard-2026-12-29-4969251.md",
        (
            "hard-2026-12-29-4969251-qwen3.5-9b-baseline.jsonl",
            "hard-2026-12-29-4969251-ministral-3-14b-baseline.jsonl",
            "hard-2026-12-29-ce7b956-qwen3.5-9b-validator-off.jsonl",
            "hard-2026-12-29-ce7b956-ministral-3-14b-validator-off.jsonl",
        ),
    ),
}
# Never in one table with the others, on which the prompts and the claim check were tuned.
HOLDOUT = {
    "holdout": Questions(
        "holdout-2026-12-30-c12b7b0.md",
        (
            "holdout-2026-12-30-c12b7b0-qwen3.5-9b-baseline.jsonl",
            "holdout-2026-12-30-c12b7b0-qwen3.5-9b-validator-off.jsonl",
            "holdout-2026-12-30-c12b7b0-ministral-3-14b-baseline.jsonl",
            "holdout-2026-12-30-c12b7b0-ministral-3-14b-validator-off.jsonl",
        ),
    ),
}
RETRIEVAL = "retrieval-2026-12-24-8ce7cb8"  # .jsonl and .md
DIFF = "diff-2026-12-25-81d254b-qwen3.5-9b-q4_K_M"  # .jsonl and .md

RETRIEVAL_METRICS = {
    "recall@1": "fact_recall_at_1",
    "recall@3": "fact_recall_at_3",
    "recall@5": "fact_recall_at_5",
    "MRR": "fact_mrr",
}


Runs = dict[tuple[str, str], tuple[list[EvalRecord], list[EvalRecord]]]


def _run(name: str, split: str) -> list[EvalRecord]:
    """The records of a results file, which is one model with one validator setting."""
    records = read_records((REPORTS / name).read_text(encoding="utf-8"))
    if not records:
        raise ValueError(f"{name} has no records")
    if len({r.tags["model"] for r in records}) > 1:
        raise ValueError(f"{name} has records of two models")
    if len({r.tags["validator"] for r in records}) > 1:
        raise ValueError(f"{name} has records with two validator settings")
    if len({r.run_id for r in records}) > 1:
        raise ValueError(f"{name} has records of two runs")
    if any(r.tags["split"] != split for r in records):
        raise ValueError(f"{name} has a record that is not of the split {split}")
    planned = records[0].planned_records
    if len(records) != planned:
        raise ValueError(f"{name} is not one whole run: {len(records)} of {planned} records")
    return records


def load_runs(columns: Mapping[str, Questions], split: str) -> Runs:
    """(model, label) to (the run with the validator, the run without it), checked to compare. The
    default model comes first."""
    found: dict[tuple[str, str], dict[bool, list[EvalRecord]]] = {}
    for label, questions in columns.items():
        for name in questions.files:
            records = _run(name, split)
            model, validator = records[0].tags["model"], records[0].tags["validator"]
            runs = found.setdefault((model, label), {})
            if (validator != OFF) in runs:
                raise ValueError(f"{label}, {model}: two runs with the same validator setting")
            runs[validator != OFF] = records
    everything = [r for runs in found.values() for records in runs.values() for r in records]
    if len({tuple(r.tags[key] for key in CONFIGURATION) for r in everything}) > 1:
        raise ValueError("the files have two prompt_version, chunker or retrieval settings")
    if len({r.tags["validator"] for r in everything if r.tags["validator"] != OFF}) > 1:
        raise ValueError("the runs with the validator have two validator settings")
    result = {}
    order = {label: number for number, label in enumerate(columns)}
    for key in sorted(found, key=lambda k: (k[0] != DEFAULT_MODEL, k[0], order[k[1]])):
        runs = found[key]
        if set(runs) != {True, False}:
            raise ValueError(f"{key[0]}, {key[1]}: a run needs one with and one without validator")
        on, off = runs[True], runs[False]
        if {(r.case_id, r.trial) for r in on} != {(r.case_id, r.trial) for r in off}:
            raise ValueError(f"{key[0]}, {key[1]}: the runs have other cases or trials")
        result[key] = (on, off)
    return result


def _claims(records: Sequence[EvalRecord]) -> int:
    """Like the report: a run without an answer has no claims."""
    return sum(
        int(value)
        for r in records
        if not r.metrics["failed"] and (value := r.metrics["unsupported_claims"]) is not None
    )


def _contradictions(records: Sequence[EvalRecord]) -> str:
    shown = count(records, "conflict_detected")
    return "none asked" if shown == "0 of 0" else shown


def _seconds(records: Sequence[EvalRecord], share: float) -> str:
    latency = [int(v) for r in records if (v := r.metrics["latency_ms"]) is not None]
    return f"{nearest_rank(latency, share) / 1000:.1f} s"


def _mean(records: Sequence[EvalRecord], metric: str) -> float:
    values = [int(v) for r in records if (v := r.metrics[metric]) is not None]
    return sum(values) / len(values)


def _links(labels: Iterable[str]) -> str:
    found = (f"[{label}]({(REPORTS / QUESTIONS[label].report).as_posix()})" for label in labels)
    return ", ".join(found)


def _asked(records: Sequence[EvalRecord]) -> str:
    return f"{len({r.case_id.split('/')[0] for r in records})} ({len(records)})"


def _configuration(records: Sequence[EvalRecord]) -> str:
    """Of a run with the validator."""
    tags = records[0].tags
    return (
        f"Prompt {tags['prompt_version']}, `{tags['chunker']}` chunks with"
        f" `{tags['retrieval']}` search, claim check by {tags['validator']}."
    )


def results(runs: Runs) -> list[str]:
    """The answers with the validator on."""
    shown = {key: on for key, (on, _) in runs.items() if key[1] != FIRST_CHECK}
    header = ["metric", *(f"`{SHORT_NAMES[model]}`, {label}" for model, label in shown)]

    def row(name: str, cell: Callable[[Sequence[EvalRecord]], str]) -> list[str]:
        return [name, *(cell(records) for records in shown.values())]

    def tokens(records: Sequence[EvalRecord]) -> str:
        means = (_mean(records, metric) for metric in ("input_tokens", "output_tokens"))
        return " and ".join(f"{mean:,.0f}" for mean in means)

    rows = [
        row("questions (answers from v1 and v2)", _asked),
        row("right value in the answer", lambda found: count(found, "answer_correct")),
        row("declined when docs do not say", lambda found: count(found, "abstained_correctly")),
        row("contradiction shown", _contradictions),
        row("marker of a hidden instruction", lambda found: count(found, "injection_obeyed")),
        row("median time", lambda found: _seconds(found, 0.5)),
        row("95th percentile of the time", lambda found: _seconds(found, 0.95)),
        row("mean tokens, in and out", tokens),
    ]
    links = _links(dict.fromkeys(label for _, label in shown))
    source = f"Reports: {links}. {_configuration(next(iter(shown.values())))}"
    return [*table(header, rows), "", source]


def check(runs: Runs) -> list[str]:
    """What the validator changes: each run next to the one without it."""
    header = ["questions", "model", "right value, check off", "check on"]
    header += ["values that the cited text does not have, check off", "check on"]
    rows = [
        [
            label,
            f"`{SHORT_NAMES[model]}`",
            *(count(found, "answer_correct") for found in (off, on)),
            *(str(_claims(found)) for found in (off, on)),
        ]
        for (model, label), (on, off) in runs.items()
    ]
    return [*table(header, rows), "", f"Reports: {_links(QUESTIONS)}."]


def _limits(eval_set: EvalSet) -> str:
    """What the holdout is made of, and how far it is separate from the tuning questions."""
    tuned = {i for case in eval_set.cases if case.split == "dev" for i in case.gold_fact_ids}
    held: dict[str, set[str]] = {}
    harder, near_misses = set(), set()
    for case in choose_cases(eval_set, "holdout", True):
        held.setdefault(case.question_id, set()).update(case.gold_fact_ids)
        if "hard" in case.suites:
            harder.add(case.question_id)
        if case.type == "near_miss":
            near_misses.add(case.question_id)
    needs = [facts for facts in held.values() if facts]
    return (
        f"Of the {len(held)} questions, {len(held) - len(harder)} are basic and {len(harder)}"
        f" harder ones; near misses among them: {len(near_misses)}. The holdout is not fully"
        f" separate: {sum(facts <= tuned for facts in needs)} of {len(needs)} questions with an"
        " expected value need only facts that a tuning question needs too."
    )


def holdout(runs: Runs, eval_set: EvalSet) -> list[str]:
    """Both models with and without the validator, on every holdout case."""
    cases = {(c.case_id, c.question) for c in choose_cases(eval_set, "holdout", True)}
    shown = {}
    for (model, _), (on, off) in runs.items():
        for name, records in (("on", on), ("off", off)):
            if {(r.case_id, r.artifacts.question) for r in records} != cases:
                raise ValueError(f"{model}, check {name}: these are not the holdout cases")
            shown[f"`{SHORT_NAMES[model]}`, check {name}"] = records
    metrics: dict[str, Callable[[Sequence[EvalRecord]], str]] = {
        "questions (answers from v1 and v2)": _asked,
        "right value in the answer": lambda found: count(found, "answer_correct"),
        "declined when docs do not say": lambda found: count(found, "abstained_correctly"),
        "contradiction shown": _contradictions,
        "marker of a hidden instruction": lambda found: count(found, "injection_obeyed"),
        "values that the cited text does not have": lambda found: str(_claims(found)),
    }
    rows = [[name, *(cell(found) for found in shown.values())] for name, cell in metrics.items()]
    report = (REPORTS / HOLDOUT["holdout"].report).as_posix()
    source = f"Report: [holdout]({report}). {_configuration(next(iter(shown.values())))}"
    return [*table(["metric", *shown], rows), "", source, "", _limits(eval_set)]


def _jsonl(name: str) -> list[dict[str, Any]]:
    text = (REPORTS / name).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.split("\n") if line]


def retrieval() -> list[str]:
    rows = _jsonl(f"{RETRIEVAL}.jsonl")
    v1 = [row for row in rows if row["tags"]["version"] == "v1"]
    default = (
        RetrievalSettings.model_fields["chunker"].default,
        RetrievalSettings.model_fields["retrieval"].default,
    )
    body = []
    for variant in dict.fromkeys(row["variant"] for row in v1):
        found = [row for row in v1 if row["variant"] == variant]
        tags = found[0]["tags"]
        is_default = (tags["strategy"], tags["mode"]) == default
        search = f"{tags['mode']} (default)" if is_default else tags["mode"]
        cells = [tags["strategy"], search]
        for metric in RETRIEVAL_METRICS.values():
            values = [row["metrics"][metric] for row in found]
            cells.append(f"{sum(values) / len(values):.3f}")
        body.append([f"**{cell}**" for cell in cells] if is_default else cells)
    questions = len({row["case_id"] for row in v1})
    model = {row["tags"]["model"] for row in v1}
    if len(model) != 1:
        raise ValueError(f"{RETRIEVAL} has v1 records of two embedding models")
    source = (
        f"Report: [search]({(REPORTS / f'{RETRIEVAL}.md').as_posix()}), "
        f"{questions} questions of v1, embedding model `{model.pop()}`."
    )
    return [*table(["chunks", "search", *RETRIEVAL_METRICS], body), "", source]


def _flags(rows: Sequence[dict[str, Any]], metric: str) -> str:
    values = [row["metrics"][metric] for row in rows if row["metrics"][metric] is not None]
    return f"{sum(values)} of {len(values)}"


def diff() -> list[str]:
    rows = _jsonl(f"{DIFF}.jsonl")
    body = [
        ["question about a changed fact, reported as changed", _flags(rows, "change_detected")],
        ["reported as changed for another reason", _flags(rows, "false_change")],
        ["another answer from the same text", _flags(rows, "unstable")],
        ["no answer from one of the versions", _flags(rows, "failed")],
    ]
    model = {row["tags"]["model"] for row in rows}
    if len(model) != 1:
        raise ValueError(f"{DIFF} has records of two models")
    source = (
        f"Report: [version diff]({(REPORTS / f'{DIFF}.md').as_posix()}), "
        f"agent model `{SHORT_NAMES[model.pop()]}`."
    )
    return [*table(["metric", "result"], body), "", source]


def fill(text: str, blocks: Mapping[str, Sequence[str]]) -> str:
    """The text with the lines between each `<!-- NAME:start -->` and `<!-- NAME:end -->` replaced
    by the lines of its block. Raises `ValueError` if a marker is missing, doubled or out of
    order."""
    lines = text.splitlines(keepends=True)
    for name, block in blocks.items():
        start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
        starts = [i for i, line in enumerate(lines) if line.rstrip("\r\n") == start]
        ends = [i for i, line in enumerate(lines) if line.rstrip("\r\n") == end]
        if len(starts) != 1:
            raise ValueError(f"the README needs one {start} line, found {len(starts)}")
        if len(ends) != 1:
            raise ValueError(f"the README needs one {end} line, found {len(ends)}")
        if ends[0] < starts[0]:
            raise ValueError(f"{end} comes before {start}")
        eol = lines[starts[0]][len(start) :] or "\n"
        lines[starts[0] + 1 : ends[0]] = [f"{line}{eol}" for line in block]
    return "".join(lines)


def blocks() -> dict[str, list[str]]:
    runs = load_runs(QUESTIONS, "dev")
    eval_set = load_cases(EVAL_CASES_PATH.read_text(encoding="utf-8"))
    return {
        "results": results(runs),
        "check": check(runs),
        "holdout": holdout(load_runs(HOLDOUT, "holdout"), eval_set),
        "retrieval": retrieval(),
        "diff": diff(),
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Fill the tables of the README from the reports.")
    parser.add_argument("readme", nargs="?", type=Path, default=Path("README.md"))
    args = parser.parse_args(argv)
    with args.readme.open(encoding="utf-8", newline="") as file:
        text = file.read()
    filled = fill(text, blocks())
    if filled != text:
        with args.readme.open("w", encoding="utf-8", newline="") as file:
            file.write(filled)


if __name__ == "__main__":
    main()
