"""Derive the v2 change list from the facts registry and write data/corpus/changes.yaml.

Usage: uv run python -m tools.corpus.changes
"""

from typing import Any

import yaml

from tools.corpus.registry import (
    FACTS_PATH,
    Registry,
    V2Added,
    V2Removed,
    V2Value,
    load_registry,
)

CHANGES_PATH = FACTS_PATH.parent / "changes.yaml"
TYPE_ORDER = ("changed_value", "removed_section", "added_section", "resolved_contradiction")
HEADER = (
    "# Generated from facts.yaml by `uv run python -m tools.corpus.changes`. Do not edit.\n"
    "# One entry per v2 change, as defined in docs/corpus-spec.md.\n"
)


def derive_changes(registry: Registry) -> list[dict[str, Any]]:
    changes: list[dict[str, Any]] = []
    removed: dict[str, list[str]] = {}
    added: dict[str, list[str]] = {}
    for fact in registry.facts:
        if isinstance(fact.v2, V2Value):
            kind = "changed_value" if fact.kind == "fact" else "resolved_contradiction"
            change: dict[str, Any] = {"type": kind, "section": fact.section, "fact_ids": [fact.id]}
            if fact.unit is not None:
                change["unit"] = fact.unit
            changes.append({**change, "v1": fact.value, "v2": fact.v2.value})
        elif isinstance(fact.v2, V2Removed):
            removed.setdefault(fact.section, []).append(fact.id)
        elif isinstance(fact.v2, V2Added):
            added.setdefault(fact.section, []).append(fact.id)
    for section, ids in removed.items():
        changes.append({"type": "removed_section", "section": section, "fact_ids": sorted(ids)})
    for section, ids in added.items():
        changes.append({"type": "added_section", "section": section, "fact_ids": sorted(ids)})
    changes.sort(key=lambda c: (TYPE_ORDER.index(c["type"]), c["fact_ids"][0]))
    return changes


def render_changes(registry: Registry) -> str:
    body = yaml.safe_dump(
        {"changes": derive_changes(registry)}, sort_keys=False, width=1000, allow_unicode=True
    )
    return HEADER + body


def main() -> None:
    CHANGES_PATH.write_text(render_changes(load_registry()), encoding="utf-8")
    print(f"wrote {CHANGES_PATH}")


if __name__ == "__main__":
    main()
