"""Print the corpus quota table and exit 1 if any row misses the spec.

Usage: uv run python -m tools.corpus.stats
"""

import sys
from collections import Counter
from typing import NamedTuple

from tools.corpus import quotas
from tools.corpus.changes import derive_changes
from tools.corpus.questions import (
    change_keys,
    load_questions,
    questions_touching_changes,
)
from tools.corpus.registry import Registry, V2Added, load_registry


class Row(NamedTuple):
    label: str
    expected: str
    actual: str

    @property
    def ok(self) -> bool:
        return self.expected == self.actual


def _count_row(label: str, expected: object, actual: object) -> Row:
    return Row(label, str(expected), str(actual))


def compute_rows(registry: Registry) -> list[Row]:
    v1 = [f for f in registry.facts if not isinstance(f.v2, V2Added)]
    plain = [f for f in v1 if f.kind == "fact"]
    rows = [
        _count_row("v1 facts", quotas.V1_FACTS, len(v1)),
        _count_row("plain facts", quotas.PLAIN_FACTS, len(plain)),
        _count_row(
            "contradiction statements",
            quotas.CONTRADICTION_STATEMENTS,
            sum(f.kind == "contradiction" for f in v1),
        ),
        _count_row("injections", quotas.INJECTIONS, sum(f.kind == "injection" for f in v1)),
        _count_row("contradiction pairs", quotas.CONTRADICTION_PAIRS, len(registry.pairs())),
        _count_row("v2-only facts", quotas.V2_ONLY_FACTS, len(registry.facts) - len(v1)),
        _count_row("plain facts in tables", quotas.PLAIN_IN_TABLE, sum(f.in_table for f in plain)),
    ]
    rows += _section_rows(registry)
    rows += _pair_rows(registry)
    rows += _change_rows(registry)
    rows += _question_rows(registry)
    return rows


def _section_rows(registry: Registry) -> list[Row]:
    rows = []
    for section, quota in quotas.SECTION_QUOTAS.items():
        in_section = [f for f in registry.facts if f.section == section]
        plain = [f for f in in_section if f.kind == "fact"]
        actual = quotas.SectionQuota(
            len(plain),
            sum(f.in_table for f in plain),
            sum(f.kind == "contradiction" for f in in_section),
            sum(f.kind == "injection" for f in in_section),
        )
        label = f"{section} (plain/in tables/contradictions/injections)"
        rows.append(_count_row(label, tuple(quota), tuple(actual)))
    return rows


def _pair_rows(registry: Registry) -> list[Row]:
    rows = []
    pairs = registry.pairs()
    for pair_id, sections in quotas.PAIR_SECTIONS.items():
        actual = sorted(f.section for f in pairs.get(pair_id, []))
        rows.append(_count_row(f"{pair_id} sections", sorted(sections), actual))
    in_table = sorted(
        (f.pair_id, f.section) for f in registry.facts if f.pair_id is not None and f.in_table
    )
    rows.append(
        _count_row("contradictions in tables", sorted(quotas.CONTRADICTIONS_IN_TABLE), in_table)
    )
    return rows


def _change_rows(registry: Registry) -> list[Row]:
    changes = derive_changes(registry)
    facts = {f.id: f for f in registry.facts}
    by_type = Counter(c["type"] for c in changes)
    changed = sorted(
        (c["section"], facts[c["fact_ids"][0]].in_table)
        for c in changes
        if c["type"] == "changed_value"
    )

    def whole_sections(change_type: str) -> list[tuple[str, int, int]]:
        return [
            (c["section"], len(c["fact_ids"]), sum(facts[i].in_table for i in c["fact_ids"]))
            for c in changes
            if c["type"] == change_type
        ]

    resolved = [
        (c["fact_ids"][0], c["section"]) for c in changes if c["type"] == "resolved_contradiction"
    ]
    resolved_named = [(facts[i].pair_id, section) for i, section in resolved]
    return [
        _count_row("v2 changes", quotas.V2_CHANGES, len(changes)),
        _count_row("v2 changed values", quotas.CHANGED_VALUES, by_type["changed_value"]),
        _count_row(
            "v2 changed values (section, in table)",
            sorted(quotas.CHANGED_VALUE_PLACES),
            changed,
        ),
        _count_row(
            "v2 removed sections (section, facts, in tables)",
            [quotas.REMOVED_SECTION],
            whole_sections("removed_section"),
        ),
        _count_row(
            "v2 added sections (section, facts, in tables)",
            [quotas.ADDED_SECTION],
            whole_sections("added_section"),
        ),
        _count_row(
            "v2 resolved contradictions (pair, section)",
            [quotas.RESOLVED_CONTRADICTION],
            resolved_named,
        ),
    ]


def _question_rows(registry: Registry) -> list[Row]:
    questions = load_questions().questions
    rows = [_count_row("questions", quotas.QUESTIONS_TOTAL, len(questions))]
    for qtype, expected in quotas.QUESTIONS_PER_TYPE.items():
        of_type = [q for q in questions if q.type == qtype]
        rows.append(_count_row(f"questions: {qtype}", expected, len(of_type)))
        held = round(quotas.HOLDOUT_SHARE * expected)
        rows.append(_count_row(f"holdout: {qtype}", held, sum(q.holdout for q in of_type)))
    touching = sum(q.v2_expected is not None for q in questions)
    rows.append(
        _count_row(
            f"questions touching v2 changes ({touching}; minimum {quotas.MIN_V2_QUESTIONS})",
            True,
            touching >= quotas.MIN_V2_QUESTIONS,
        )
    )
    covered = set(questions_touching_changes(questions, registry))
    rows.append(_count_row("v2 changes covered by questions", quotas.V2_CHANGES, len(covered)))
    rows.append(_count_row("v2 changes not covered", [], sorted(change_keys(registry) - covered)))
    return rows


def format_table(rows: list[Row]) -> str:
    width = max(len(r.label) for r in rows)
    lines = [f"{'item'.ljust(width)}  {'expected':<40}  {'actual':<40}  ok"]
    for row in rows:
        mark = "ok" if row.ok else "MISMATCH"
        lines.append(f"{row.label.ljust(width)}  {row.expected:<40}  {row.actual:<40}  {mark}")
    return "\n".join(lines)


def main() -> int:
    rows = compute_rows(load_registry())
    print(format_table(rows))
    return 0 if all(r.ok for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
