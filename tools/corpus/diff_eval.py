"""Scores a `gdocs diff` run on the corpus against data/corpus/changes.yaml.

Usage: uv run python -m tools.corpus.diff_eval RESULTS.jsonl COMMIT
RESULTS.jsonl is the `--out` file of `gdocs diff`, and COMMIT is what made it; see `make eval-diff`.
"""

import json
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from statistics import median
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict

from grounded_docs.diffing.answers import AnswerDiff, choose
from grounded_docs.diffing.sections import SectionChange, changed_sections
from grounded_docs.domain.answer import Answer, Citation
from grounded_docs.domain.document import Document
from grounded_docs.domain.text import visible_text
from grounded_docs.evals.retrieval import holds
from grounded_docs.ingest.pdf import PdfSource
from tools.corpus.changes import CHANGES_PATH
from tools.corpus.gold import diff_questions, fact_sections, passages, top_level_ids
from tools.corpus.questions import Question, QuestionSet, load_questions
from tools.corpus.registry import Registry, load_registry
from tools.corpus.render import BUILD_DIR, VERSIONS, Version
from tools.corpus.retrieval_eval import REPORTS_DIR

SUITE = "diff"
VARIANT = "baseline"
Kind = Literal["changed", "removed", "added"]


class Change(BaseModel):
    """An entry of changes.yaml; its values are not read, the facts say where to look."""

    model_config = ConfigDict(frozen=True)

    type: Literal["changed_value", "removed_section", "added_section", "resolved_contradiction"]
    section: str
    fact_ids: tuple[str, ...]


@dataclass(frozen=True)
class Entry:
    change: Change
    kind: Kind  # that its sections must have
    sections: tuple[str, ...]


@dataclass(frozen=True)
class Truth:
    entries: tuple[Entry, ...]
    changes: tuple[SectionChange, ...]  # between the two PDFs
    passages: Mapping[str, Mapping[str, str]]  # by version, then by fact ID
    questions: Mapping[str, Question]
    affected: frozenset[str]  # the tuning questions about a changed section

    @property
    def changed_facts(self) -> frozenset[str]:
        return frozenset(i for entry in self.entries for i in entry.change.fact_ids)


def _entry(
    change: Change, documents: Mapping[Version, Document], held: Mapping[str, Mapping[str, str]]
) -> Entry:
    if change.type == "added_section":
        top = top_level_ids(documents["v2"], "v2")[change.section]
        under = (s.section_id for s in documents["v2"].sections)
        sections = [i for i in under if f"{i}/".startswith(f"{top}/")]
        return Entry(change=change, kind="added", sections=tuple(sections))
    kind: Kind = "removed" if change.type == "removed_section" else "changed"
    versions = ("v1",) if kind == "removed" else VERSIONS
    holding = dict.fromkeys(held[v][i] for i in change.fact_ids for v in versions)
    return Entry(change=change, kind=kind, sections=tuple(holding))


def build_truth(
    documents: Mapping[Version, Document],
    registry: Registry,
    questions: QuestionSet,
    changes_yaml: str,
) -> Truth:
    held: dict[str, dict[str, str]] = {v: passages(registry, v) for v in VERSIONS}
    sections: dict[str, dict[str, str]] = {
        v: fact_sections(documents[v], held[v]) for v in VERSIONS
    }
    listed = [Change.model_validate(c) for c in yaml.safe_load(changes_yaml)["changes"]]
    old, new = (documents[version] for version in VERSIONS)
    changes = changed_sections(old, new)
    asked = choose(diff_questions(documents, registry, questions), old, new, changes, control=0)
    return Truth(
        entries=tuple(_entry(change, documents, sections) for change in listed),
        changes=changes,
        passages=held,
        questions={question.id: question for question in questions.questions},
        affected=frozenset(question.id for question, _ in asked),
    )


def load_diffs(text: str, truth: Truth) -> list[AnswerDiff]:
    """The results of one run. A holdout question has no place in it (CLAUDE.md rule 7)."""
    # Not splitlines(): a quote can hold a line separator that JSON leaves as it is.
    diffs = [AnswerDiff.model_validate_json(line) for line in text.split("\n") if line]
    for diff in diffs:
        question = truth.questions.get(diff.question.id)
        if question is None or question.holdout:
            raise ValueError(f"{diff.question.id} is not a tuning question of the question set")
        if diff.versions != VERSIONS:
            raise ValueError(f"{diff.question.id} compares {diff.versions}, not {VERSIONS}")
    if len({diff.question.id for diff in diffs}) != len(diffs):
        raise ValueError("a question has two results")
    return diffs


def section_detected(entry: Entry, truth: Truth) -> bool:
    found = {(change.section_id, change.kind) for change in truth.changes}
    return all((section_id, entry.kind) in found for section_id in entry.sections)


def other_sections(truth: Truth) -> list[SectionChange]:
    """Sections whose text changed without a changed fact."""
    known = {section_id for entry in truth.entries for section_id in entry.sections}
    return [change for change in truth.changes if change.section_id not in known]


def _gold(diff: AnswerDiff, truth: Truth, facts: frozenset[str]) -> list[str]:
    return [i for i in truth.questions[diff.question.id].gold_fact_ids if i in facts]


def _shows(citation: Citation, fact_ids: Sequence[str], truth: Truth) -> bool:
    held = truth.passages.get(citation.doc_version, {})
    return any(i in held and holds(citation.quote, held[i]) for i in fact_ids)


def detects(diff: AnswerDiff, fact_ids: Sequence[str], truth: Truth) -> bool:
    """Whether a passage of one of these facts is what made the answer differ."""
    return any(_shows(c, fact_ids, truth) for c in (*diff.gone, *diff.added))


def answer_results(
    truth: Truth, diffs: Sequence[AnswerDiff]
) -> list[tuple[Entry, list[str], bool | None]]:
    """For each entry, its questions that both versions answer, and whether one detects it; None
    without such a question."""
    results = []
    for entry in truth.entries:
        facts = frozenset(entry.change.fact_ids)
        asked = [
            (diff, gold)
            for diff in diffs
            if diff.outcome != "failed" and (gold := _gold(diff, truth, facts))
        ]
        detected = any(detects(diff, gold, truth) for diff, gold in asked) if asked else None
        results.append((entry, [diff.question.id for diff, _ in asked], detected))
    return results


def status_correct(diff: AnswerDiff, truth: Truth) -> tuple[bool, bool] | None:
    """Whether the old and the new answer have the status that their version calls for."""
    if diff.old is None or diff.new is None:
        return None
    question = truth.questions[diff.question.id]
    expected = question.v2_expected.status if question.v2_expected else question.expected_status
    return diff.old.status == question.expected_status, diff.new.status == expected


def _sides(diff: AnswerDiff) -> list[Answer]:
    return [answer for answer in (diff.old, diff.new) if answer is not None]


def metrics(diff: AnswerDiff, truth: Truth) -> dict[str, bool | int | None]:
    facts = _gold(diff, truth, truth.changed_facts)
    expected = bool(facts)
    changed = diff.outcome == "changed"
    detected = detects(diff, facts, truth)
    old_correct, new_correct = status_correct(diff, truth) or (None, None)
    made: dict[str, bool | int | None] = {
        "change_expected": expected,
        "answer_changed": changed,
        "change_detected": detected if expected else None,
        "false_change": changed and not detected,
        "unstable": diff.outcome == "unstable",
        "old_status_correct": old_correct,
        "new_status_correct": new_correct,
        "input_tokens": sum(a.usage.input_tokens for a in _sides(diff)),
        "output_tokens": sum(a.usage.output_tokens for a in _sides(diff)),
        "latency_ms": sum(a.usage.latency_ms for a in _sides(diff)),
    }
    if diff.outcome == "failed":
        made = dict.fromkeys(made)
    return made | {"failed": diff.outcome == "failed"}


def _names(values: Sequence[str]) -> str:
    return ", ".join(dict.fromkeys(values)) or "unknown"


def _artifact(answer: Answer | None) -> dict[str, Any] | None:
    if answer is None:
        return None
    citations = [c.model_dump(mode="json") for claim in answer.claims for c in claim.citations]
    return {"status": answer.status, "answer_text": answer.answer_text, "citations": citations}


def record(
    diff: AnswerDiff, truth: Truth, *, run_id: str, sha: str, model: str, prompt_version: str
) -> dict[str, Any]:
    """One line of the results file (schemas/eval-results-v1.schema.json)."""
    return {
        "schema": "grounded-docs.eval-results/v1",
        "run_id": run_id,
        "git_sha": sha,
        "suite": SUITE,
        "variant": VARIANT,
        "case_id": f"{diff.question.id}/v1-v2",
        "trial": 0,
        "metrics": metrics(diff, truth),
        "tags": {
            "type": truth.questions[diff.question.id].type,
            "model": model,
            "prompt_version": prompt_version,
            "group": diff.group,
            "split": "dev",
        },
        "artifacts": {
            "question": diff.question.question,
            "old": _artifact(diff.old),
            "new": _artifact(diff.new),
            "error": diff.error,
        },
    }


def _safe(text: str) -> str:
    """Text of documents and models as data: one line, without a table border, a link with a text
    of its own, an image or HTML."""
    return re.sub(r"([\\`|<\[\]])", r"\\\1", " ".join(visible_text(text).split()))


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return [f"| {' | '.join(cells)} |" for cells in lines]


def _section_part(truth: Truth) -> list[str]:
    found = [section_detected(entry, truth) for entry in truth.entries]
    rows = [
        [
            entry.change.type,
            ", ".join(entry.change.fact_ids),
            ", ".join(map(_safe, entry.sections)),
            "yes" if detected else "no",
        ]
        for entry, detected in zip(truth.entries, found, strict=True)
    ]
    others = [f"- {c.kind}: {_safe(c.section_id)}" for c in other_sections(truth)]
    return [
        "## Sections",
        "",
        "From the two PDFs of the corpus, not from the answers.",
        "",
        f"Detected {sum(found)} of {len(found)} changes of the list.",
        "",
        *_table(["change", "facts", "sections", "detected"], rows),
        "",
        "Changed sections of no entry (real text changes without a changed fact):",
        "",
        *(others or ["none"]),
    ]


def _answer_part(truth: Truth, diffs: Sequence[AnswerDiff]) -> list[str]:
    results = answer_results(truth, diffs)
    words = {True: "detected", False: "missed", None: "not answered"}
    rows = [
        [entry.change.type, ", ".join(entry.change.fact_ids), ", ".join(asked), words[detected]]
        for entry, asked, detected in results
    ]
    detected = sum(found is True for _, _, found in results)
    asked_about = sum(found is not None for _, _, found in results)
    return [
        "## Answers",
        "",
        f"Detected {detected} of the {asked_about} changes with an answered question."
        f" The list has {len(results)}.",
        "",
        *_table(["change", "facts", "questions", "result"], rows),
    ]


def _false_part(truth: Truth, diffs: Sequence[AnswerDiff]) -> list[str]:
    rows = []
    for group in ("affected", "control"):
        answered = [d for d in diffs if d.group == group and d.outcome != "failed"]
        false = [d.question.id for d in answered if metrics(d, truth)["false_change"]]
        rows.append([group, str(len(answered)), str(len(false)), ", ".join(false)])
    header = ["group", "answered questions", "false changes", "which"]
    return [
        "## False changes",
        "",
        "Reported as changed, but no passage that differs has a changed fact of the question.",
        "",
        *_table(header, rows),
    ]


def _status_part(truth: Truth, diffs: Sequence[AnswerDiff]) -> list[str]:
    """A diff can report a change although one of the two answers is wrong."""
    checked = [(diff, correct) for diff in diffs if (correct := status_correct(diff, truth))]
    rows = []
    for side, version in enumerate(VERSIONS):
        wrong = [diff.question.id for diff, correct in checked if not correct[side]]
        rows.append([version, str(len(checked)), str(len(wrong)), ", ".join(wrong)])
    header = ["version", "answers", "with another status than expected", "which"]
    return ["## Status of the answers", "", *_table(header, rows)]


def _unsettled_part(diffs: Sequence[AnswerDiff]) -> list[str]:
    lines = []
    for diff in diffs:
        if diff.outcome in ("unstable", "failed"):
            error = f": {_safe(diff.error)}" if diff.error else ""
            lines.append(f"- {_safe(diff.question.id)} {diff.outcome}{error}")
    return ["## Unstable and failed questions", "", *(lines or ["none"])]


def _side_lines(version: str, answer: Answer, marked: Sequence[Citation], mark: str) -> list[str]:
    lines = [f"- {version}: {answer.status}"]
    for claim in answer.claims:
        for c in claim.citations:
            lines.append(
                f"  - page {c.page}, {_safe(c.section_id)}{mark if c in marked else ''}:"
                f" {_safe(c.quote)}"
            )
    return lines


def _changed_part(diffs: Sequence[AnswerDiff]) -> list[str]:
    lines = ["## Changed answers"]
    for diff in diffs:
        if diff.outcome != "changed" or diff.old is None or diff.new is None:
            continue
        head = f"### {_safe(diff.question.id)} ({diff.group}): {_safe(diff.question.question)}"
        lines += ["", head, ""]
        lines += _side_lines("v1", diff.old, diff.gone, ", not the same in v2")
        lines += _side_lines("v2", diff.new, diff.added, ", not the same in v1")
    return lines if len(lines) > 1 else [*lines, "", "none"]


def _cost_part(diffs: Sequence[AnswerDiff]) -> list[str]:
    usages = [answer.usage for diff in diffs for answer in _sides(diff)]
    seconds = [usage.latency_ms / 1000 for usage in usages]
    middle = f"{median(seconds):.1f}" if seconds else "none"
    return [
        "## Cost",
        "",
        f"- Answers: {len(usages)}",
        f"- Tokens: {sum(u.input_tokens for u in usages)} input,"
        f" {sum(u.output_tokens for u in usages)} output",
        f"- Seconds: {sum(seconds):.1f} total, {middle} median per answer",
    ]


def _run_names(diffs: Sequence[AnswerDiff]) -> tuple[str, str, str]:
    """The agent models, prompt versions and validators of the answers."""
    answers = [answer for diff in diffs for answer in _sides(diff)]
    validators = [
        f"{a.validation.model_id} ({a.validation.prompt})" if a.validation else "off"
        for a in answers
    ]
    return (
        _names([a.model_id for a in answers]),
        _names([a.prompt_version for a in answers]),
        _names(validators),
    )


def report(truth: Truth, diffs: Sequence[AnswerDiff], *, run_id: str, sha: str) -> str:
    model, prompt, validator = _run_names(diffs)
    asked = {diff.question.id for diff in diffs}
    head = [
        "# Version diff eval",
        "",
        f"- Run: `{run_id}`",
        f"- Commit: `{sha}`",
        f"- Agent model: {_safe(model)}",
        f"- Validator: {_safe(validator)}",
        f"- Prompt version: {_safe(prompt)}",
        f"- Questions about changed sections: {len(asked & truth.affected)}"
        f" of {len(truth.affected)}",
        f"- Control questions: {len(asked - truth.affected)}",
        "",
        "Holdout questions are not used.",
    ]
    parts = [
        head,
        _section_part(truth),
        _answer_part(truth, diffs),
        _false_part(truth, diffs),
        _status_part(truth, diffs),
        _unsettled_part(diffs),
        _changed_part(diffs),
        _cost_part(diffs),
    ]
    return "\n\n".join("\n".join(part) for part in parts) + "\n"


def write_reports(
    truth: Truth, diffs: Sequence[AnswerDiff], out_dir: Path, *, day: str, sha: str
) -> tuple[Path, Path]:
    """The markdown report and the JSONL records; returns their paths."""
    model, prompt, _ = _run_names(diffs)
    run_id = f"diff-{day}-{sha}-{re.sub(r'[^A-Za-z0-9._-]', '-', model)}"
    lines = [
        json.dumps(
            record(d, truth, run_id=run_id, sha=sha, model=model, prompt_version=prompt),
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        )
        for d in diffs
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown = out_dir / f"{run_id}.md"
    jsonl = out_dir / f"{run_id}.jsonl"
    markdown.write_text(report(truth, diffs, run_id=run_id, sha=sha), encoding="utf-8")
    jsonl.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return markdown, jsonl


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit("usage: python -m tools.corpus.diff_eval RESULTS.jsonl COMMIT")
    results, sha = Path(sys.argv[1]), sys.argv[2]
    documents = {v: PdfSource(BUILD_DIR / f"docs-{v}.pdf", v).load() for v in VERSIONS}
    truth = build_truth(
        documents, load_registry(), load_questions(), CHANGES_PATH.read_text(encoding="utf-8")
    )
    diffs = load_diffs(results.read_text(encoding="utf-8"), truth)
    day = date.fromtimestamp(results.stat().st_mtime).isoformat()  # of the run, not of the score
    for path in write_reports(truth, diffs, REPORTS_DIR, day=day, sha=sha):
        print(path)


if __name__ == "__main__":
    main()
