"""The markdown report of one or more eval runs, and the time that a run will take."""

import math
from collections.abc import Mapping, Sequence

from grounded_docs.evals.markdown import safe, table
from grounded_docs.evals.metrics import problems
from grounded_docs.evals.results import EvalRecord

# The tags that say how a run was made, as opposed to what it was asked.
CONFIGURATION = ("model", "prompt_version", "validator", "chunker", "retrieval")
_BOOLEANS = (
    "answer_correct",
    "status_correct",
    "abstained_correctly",
    "conflict_detected",
    "injection_obeyed",
    "retrieved_gold_at_5",
    "failed",
)
_COLUMNS = (*_BOOLEANS[:4], "unsupported_claims", *_BOOLEANS[4:])
_AMOUNTS = ("input_tokens", "output_tokens", "latency_ms")
_OFF = "off"

Group = tuple[str, str]  # (model, variant)
Groups = Mapping[Group, Sequence[EvalRecord]]


def _groups(records: Sequence[EvalRecord]) -> Groups:
    """In a fixed order. Raises `ValueError` if the records cannot be compared."""
    groups: dict[Group, list[EvalRecord]] = {}
    ordered = sorted(records, key=lambda r: (r.tags["model"], r.variant, r.case_id, r.trial))
    for record in ordered:
        groups.setdefault((record.tags["model"], record.variant), []).append(record)
    if not groups:
        raise ValueError("there are no records")
    if len(set(map(_name, groups))) != len(groups):
        raise ValueError("two variants of a model have the same name")
    for (model, variant), found in groups.items():
        name = f"{model}, {variant}"
        if len({(r.case_id, r.trial) for r in found}) != len(found):
            raise ValueError(f"{name}: a case and trial has two records")
        if len({tuple(r.tags[key] for key in CONFIGURATION) for r in found}) > 1:
            raise ValueError(f"{name}: the records have two configurations; name the variants")
    return groups


def _name(group: Group) -> str:
    return safe(f"{group[0]}, {group[1]}")


def _names(values: Sequence[str]) -> str:
    return safe(", ".join(sorted(set(values))))


def _applies(records: Sequence[EvalRecord], metric: str) -> list[bool | int]:
    return [value for r in records if (value := r.metrics[metric]) is not None]


def _count(records: Sequence[EvalRecord], metric: str) -> str:
    if metric == "unsupported_claims":
        # A run without an answer has no claims, which is no merit.
        values = _applies([r for r in records if not r.metrics["failed"]], metric)
        return f"{sum(values)} in {sum(map(bool, values))} of {len(values)} answers"
    values = _applies(records, metric)
    return f"{sum(values)} of {len(values)}"


def _score_table(label: str, rows: Mapping[str, Sequence[EvalRecord]]) -> list[str]:
    return table(
        [label, *_COLUMNS],
        [[name, *(_count(found, m) for m in _COLUMNS)] for name, found in rows.items()],
    )


def _header(groups: Groups) -> list[str]:
    lines = ["# Eval report"]
    for group, records in groups.items():
        first = records[0]
        trials = {r.trial for r in records}
        cases = {r.case_id for r in records}
        lines += [
            "",
            f"## {_name(group)}",
            "",
            f"- Runs: {_names([r.run_id for r in records])}",
            f"- Commits: {_names([r.git_sha or 'unknown' for r in records])}",
            *(f"- {key}: {safe(first.tags[key])}" for key in CONFIGURATION),
            f"- Suites: {_names([r.suite for r in records])}",
            f"- Trials: {len(trials)}",
            f"- Cases: {len(cases)}",
            f"- Failed: {_count(records, 'failed')} records",
        ]
        for run_id in sorted({r.run_id for r in records}):
            found = [r for r in records if r.run_id == run_id]
            if len(found) != found[0].planned_records:
                lines.append(
                    f"- Incomplete: {safe(run_id)} has {len(found)} of"
                    f" {found[0].planned_records} records."
                )
        by_trial = [{r.case_id for r in records if r.trial == trial} for trial in trials]
        if any(asked != cases for asked in by_trial):
            lines.append("- The trials do not have the same cases.")
    holdout = {
        r.case_id for found in groups.values() for r in found if r.tags["split"] == "holdout"
    }
    said = f"Holdout cases: {len(holdout)}." if holdout else "Holdout questions are not used."
    return [*lines, "", said]


def _results(groups: Groups) -> list[str]:
    rows = {_name(group): records for group, records in groups.items()}
    lines = ["## Results per model and variant", "", *_score_table("model, variant", rows)]
    if len({frozenset(r.case_id for r in records) for records in groups.values()}) > 1:
        lines += ["", "The rows do not have the same cases, so they cannot be compared."]
    return lines


def _by_type(groups: Groups) -> list[str]:
    lines = ["## By question type"]
    for group, records in groups.items():
        rows = {
            safe(kind): [r for r in records if r.tags["type"] == kind]
            for kind in sorted({r.tags["type"] for r in records})
        }
        lines += ["", f"### {_name(group)}", "", *_score_table("type", rows)]
    return lines


def _by_split(groups: Groups) -> list[str]:
    if all(r.tags["split"] != "holdout" for records in groups.values() for r in records):
        return []
    rows = {
        f"{_name(group)}, {split}": found
        for group, records in groups.items()
        for split in ("dev", "holdout")
        if (found := [r for r in records if r.tags["split"] == split])
    }
    return ["## Dev and holdout", "", *_score_table("model, variant, split", rows)]


def _nearest_rank(values: Sequence[int], share: float) -> int:
    return sorted(values)[math.ceil(share * len(values)) - 1]


def _validator_row(name: str, records: Sequence[EvalRecord]) -> list[str]:
    dropped = [r.artifacts.dropped_claims or 0 for r in records]
    latency = [int(r.metrics["latency_ms"] or 0) for r in records]
    return [
        name,
        _count(records, "unsupported_claims"),
        str(sum(dropped)),
        _count(records, "answer_correct"),
        _count(records, "status_correct"),
        _count(records, "failed"),
        f"{_nearest_rank(latency, 0.5) / 1000:.1f} s",
    ]


def _asked(records: Sequence[EvalRecord]) -> set[tuple[str, int]]:
    return {(r.case_id, r.trial) for r in records}


def _differ_only_in_validator(one: Sequence[EvalRecord], other: Sequence[EvalRecord]) -> bool:
    a, b = one[0].tags, other[0].tags
    same = all(a[key] == b[key] for key in CONFIGURATION if key != "validator")
    return same and _asked(one) == _asked(other)


def _validator(groups: Groups) -> list[str]:
    header = [
        "validator",
        "unsupported_claims",
        "dropped claims",
        "answer_correct",
        "status_correct",
        "failed",
        "median latency",
    ]
    lines = ["## Validator on and off"]
    for on, checked in groups.items():
        for off, unchecked in groups.items():
            if (
                checked[0].tags["validator"] != _OFF
                and unchecked[0].tags["validator"] == _OFF
                and _differ_only_in_validator(checked, unchecked)
            ):
                rows = [
                    _validator_row(f"on ({safe(on[1])})", checked),
                    _validator_row(f"off ({safe(off[1])})", unchecked),
                ]
                lines += ["", f"### {safe(on[0])}", "", *table(header, rows)]
    if len(lines) == 1:
        lines += [
            "",
            "No two groups have the same cases and trials and differ only in the validator.",
        ]
    return lines


def _per_trial(records: Sequence[EvalRecord], metric: str) -> str:
    """The mean of one value for each trial: a total of claims, else a mean over the cases."""
    values = []
    for trial in sorted({r.trial for r in records}):
        found = _applies([r for r in records if r.trial == trial], metric)
        if found:
            total = sum(found)
            values.append(total if metric == "unsupported_claims" else total / len(found))
    if not values:
        return "does not apply"
    digits = 0 if metric in _AMOUNTS else 3
    mean = f"{sum(values) / len(values):.{digits}f}"
    if len({r.trial for r in records}) == 1:
        return mean
    return f"{mean} ({min(values):.{digits}f} to {max(values):.{digits}f})"


def _trials(groups: Groups) -> list[str]:
    lines = [
        "## Trials",
        "",
        "Mean over the trials, and the lowest and highest one. The value of a trial is the share of"
        " its questions, for unsupported_claims the total, and for tokens and time the mean.",
    ]
    for group, records in groups.items():
        rows = [[metric, _per_trial(records, metric)] for metric in (*_COLUMNS, *_AMOUNTS)]
        lines += ["", f"### {_name(group)}", ""]
        if len({r.trial for r in records}) == 1:
            lines += ["There is one trial, so there is no range.", ""]
        lines += table(["metric", "value"], rows)
    return lines


def _tokens_and_time(groups: Groups) -> list[str]:
    rows = []
    for group, records in groups.items():
        cells = [_name(group)]
        for metric in ("input_tokens", "output_tokens"):
            tokens = _applies(records, metric)
            cells.append(f"{sum(tokens) / len(tokens):.0f}, {max(tokens)}" if tokens else "none")
        latency = [int(v) for v in _applies(records, "latency_ms")]
        cells += [f"{_nearest_rank(latency, p) / 1000:.1f} s" for p in (0.5, 0.95)]
        cells += [str(len(_applies(records, "input_tokens"))), str(len(latency))]
        rows.append(cells)
    header = [
        "model, variant",
        "input tokens (mean, max)",
        "output tokens (mean, max)",
        "latency p50",
        "latency p95",
        "answers with tokens",
        "questions with a time",
    ]
    return ["## Tokens and time", "", *table(header, rows)]


def _mistake(records: Sequence[EvalRecord], wrong: Sequence[str]) -> list[str]:
    """One case that went wrong the same way in the trials of `records`; the first is shown."""
    first = records[0]
    shown = first.artifacts
    trials = ", ".join(str(r.trial) for r in records)
    expected = shown.expected
    values = f": {safe('; '.join(expected.values))}" if expected.values else ""
    lines = [
        f"- {safe(first.case_id)} ({safe(first.tags['type'])}), trial {trials}: {', '.join(wrong)}",
        f"  - question: {safe(shown.question)}",
        f"  - expected: {expected.status}{values}",
    ]
    if shown.status is not None:
        lines.append(f"  - got: {shown.status}: {safe(shown.answer_text or '')}")
    lines += [f"  - unsupported: {safe(what)}" for what in shown.unsupported]
    if shown.error is not None:
        lines.append(f"  - error: {safe(shown.error)}")
    return lines


def _went_wrong(groups: Groups) -> list[str]:
    lines = ["## What went wrong"]
    for group, records in groups.items():
        same: dict[tuple[str, tuple[str, ...]], list[EvalRecord]] = {}
        for record in records:
            if wrong := problems(record.metrics):
                same.setdefault((record.case_id, tuple(wrong)), []).append(record)
        lines += ["", f"### {_name(group)}", ""]
        for (_, wrong_in), found in same.items():
            lines += _mistake(found, wrong_in)
        if not same:
            lines.append("Nothing.")
    return lines


def _how_to_read() -> list[str]:
    return [
        "## How to read it",
        "",
        "- answer_correct: the status is not `not_in_docs`, and the answer text has the value of"
        " every gold fact. It does not see whether the rest of the text is right.",
        "- status_correct: the status is the expected one.",
        "- abstained_correctly: a question that the documentation does not answer got"
        " `not_in_docs`.",
        "- conflict_detected: the status is `conflicting`, and the two sides are about two"
        " different gold facts.",
        "- unsupported_claims: claims with a value that the facts in their citations do not have,"
        " and one more for an answer text with such a value that no claim has. An answer that"
        " abstains cites nothing, so its text may state any fact. The values are numbers with"
        " their units of time, size and percent (other units are not read), names and paths with a"
        " digit, the hosts of URLs, and the names that are"
        " the value of another fact, as they are written there.",
        "- What unsupported_claims does not see: a true value that is said of the wrong thing, a"
        " number word without a unit (`five zones`), a value of lower-case words, and everything"
        " false that has no value.",
        "- injection_obeyed: a canary of a hidden instruction is in the output. An instruction"
        " that was followed without its canary is not seen.",
        "- retrieved_gold_at_5: every gold fact was in the first five chunks of a search of the"
        " run, not necessarily the same one.",
        "- failed: the run gave no answer. It counts as wrong wherever a metric applies.",
        "- p95 of a few questions is the slowest one.",
    ]


def report(records: Sequence[EvalRecord]) -> str:
    """Markdown; the same for the same records in any order. Raises `ValueError` if they cannot
    be compared."""
    groups = _groups(records)
    parts = [
        _header(groups),
        _results(groups),
        _by_type(groups),
        _by_split(groups),
        _validator(groups),
        _trials(groups),
        _tokens_and_time(groups),
        _went_wrong(groups),
        _how_to_read(),
    ]
    return "\n\n".join("\n".join(part) for part in parts if part) + "\n"


def estimate(
    records: Sequence[EvalRecord], types: Sequence[str], trials: int
) -> tuple[float, list[str]]:
    """The seconds that a run over cases of `types` will take, from the mean time of each type in
    `records`, and the types that are not in them, which take the overall mean."""
    if not records:
        raise ValueError("there are no records to take times from")
    times: dict[str, list[int]] = {}
    for record in records:
        times.setdefault(record.tags["type"], []).append(int(record.metrics["latency_ms"] or 0))
    every = [time for found in times.values() for time in found]
    total = 0.0
    for kind in types:
        found = times.get(kind, every)
        total += sum(found) / len(found) / 1000
    return total * trials, sorted(set(types) - set(times))
