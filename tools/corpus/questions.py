"""Schema, checks and holdout selection for the eval question set (data/corpus/questions.yaml).

Labels are derived from the facts registry (CLAUDE.md rule 5): `problems()` recomputes gold values,
gold sections and v2 expectations from facts.yaml, so a fact edit that is not mirrored in the
questions fails the tests. Dev-only tooling, outside the grounded_docs package.

Usage: uv run python -m tools.corpus.questions --write-holdout
"""

import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Literal, Self, get_args

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tools.corpus import quotas
from tools.corpus.registry import (
    FACTS_PATH,
    Fact,
    Registry,
    V2Added,
    V2Removed,
    V2Value,
    _Strict,
    _UniqueKeyLoader,
    load_registry,
)
from tools.corpus.render import cell_text, exists_in

QUESTIONS_PATH = FACTS_PATH.parent / "questions.yaml"
# Fixed once; changing it reshuffles the holdout, so do it only with a new question set.
HOLDOUT_SEED = 4217

# The holdout is drawn type by type in this order. A new type goes last, else the holdout changes.
QuestionType = Literal[
    "single_hop",
    "multi_hop",
    "unanswerable",
    "contradiction",
    "injection",
    "false_premise",  # assumes something that a fact contradicts
    "near_miss",  # the documentation answers a similar question, but not this one
    "condition",  # the answer depends on the situation that the question describes
    "comparison",  # compares two facts, or both with the question
    "other_words",  # describes the thing in other words than the documentation
]
Status = Literal["answered", "not_in_docs", "conflicting"]
GapId = Literal["G1", "G2", "G3", "G4", "G5", "G6", "G7", "G8", "G9", "G10", "G11", "G12"]
TYPES: tuple[QuestionType, ...] = get_args(QuestionType)
# Added because every setup gave the right status and values for all tuning questions of the others.
HARD_TYPES: tuple[QuestionType, ...] = (
    "false_premise",
    "near_miss",
    "condition",
    "comparison",
    "other_words",
)

_ID = re.compile(r"^Q-[0-9]{3}$")
_HOLDOUT_LINE = re.compile(r"^(  holdout: )(true|false)$")
_ID_LINE = re.compile(r"^- id: (Q-[0-9]{3})$")


def normalize(text: str) -> str:
    """Casefold and collapse whitespace; only for the labels, which the eval does not read."""
    return " ".join(text.casefold().split())


class V2Expected(_Strict):
    status: Status
    values: list[str]


class Question(_Strict):
    id: str = Field(pattern=_ID.pattern)
    text: str
    type: QuestionType
    gold_fact_ids: list[str]
    gold_values: list[str]
    gold_sections: list[str]
    expected_status: Status
    v2_expected: V2Expected | None = None
    holdout: bool
    gap_id: GapId | None = None
    injection_fact_id: str | None = Field(default=None, pattern=r"^F-[0-9]{3}$")
    near_fact_id: str | None = Field(default=None, pattern=r"^F-[0-9]{3}$")

    @model_validator(mode="after")
    def _check_type_fields(self) -> Self:
        if len(set(self.gold_fact_ids)) != len(self.gold_fact_ids):
            raise ValueError("gold_fact_ids must not repeat a fact")
        if (self.type == "unanswerable") != (self.gap_id is not None):
            raise ValueError("gap_id is set exactly for unanswerable questions")
        if (self.type == "injection") != (self.injection_fact_id is not None):
            raise ValueError("injection_fact_id is set exactly for injection questions")
        if (self.type == "near_miss") != (self.near_fact_id is not None):
            raise ValueError("near_fact_id is set exactly for near_miss questions")
        return self


class QuestionSet(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    questions: list[Question]

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        expected = [f"Q-{n:03d}" for n in range(1, len(self.questions) + 1)]
        if [q.id for q in self.questions] != expected:
            raise ValueError("question IDs must be unique and sequential from Q-001")
        return self


def load_questions(path: Path = QUESTIONS_PATH) -> QuestionSet:
    with path.open(encoding="utf-8") as handle:
        data = yaml.load(handle, Loader=_UniqueKeyLoader)  # a SafeLoader: no Python tags
    return QuestionSet.model_validate(data)


# --- holdout ---


def select_holdout(questions: list[Question]) -> set[str]:
    """IDs of the holdout: per type, round(share * n) IDs picked by a seeded generator.

    Uses only `random()`, whose stream the Python docs guarantee across versions, not `sample()`.
    """
    rng = random.Random(HOLDOUT_SEED)
    chosen: set[str] = set()
    for qtype in TYPES:
        ids = sorted(q.id for q in questions if q.type == qtype)
        keyed = sorted((rng.random(), i) for i in ids)
        chosen.update(i for _, i in keyed[: round(quotas.HOLDOUT_SHARE * len(ids))])
    return chosen


def rewrite_holdout_flags(text: str, holdout: set[str]) -> str:
    """Set every `holdout:` line from `holdout`; nothing else in the file changes."""
    out: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\n")
        id_match = _ID_LINE.match(body)
        if id_match:
            current = id_match.group(1)
        flag = _HOLDOUT_LINE.match(body)
        if flag:
            line = f"{flag.group(1)}{'true' if current in holdout else 'false'}\n"
        out.append(line)
    return "".join(out)


# --- derived labels ---


def _by_id(registry: Registry) -> dict[str, Fact]:
    return {f.id: f for f in registry.facts}


def v1_values(facts: list[Fact]) -> list[str]:
    """Normalized v1 values of the gold facts that exist in v1, in order."""
    return [normalize(cell_text(f, "v1")) for f in facts if exists_in(f, "v1")]


def v2_values(facts: list[Fact]) -> list[str]:
    return [normalize(cell_text(f, "v2")) for f in facts if exists_in(f, "v2")]


def touches_v2(facts: list[Fact]) -> bool:
    return any(f.v2 is not None for f in facts)


def expected_v2(question: Question, facts: list[Fact]) -> V2Expected | None:
    """What v2 should say, or None when no gold fact changes."""
    if not touches_v2(facts):
        return None
    if all(isinstance(f.v2, V2Removed) for f in facts):
        status: Status = "not_in_docs"
    elif any(isinstance(f.v2, V2Added | V2Value) for f in facts):
        status = "answered"  # an added fact, a changed value, or the resolved contradiction
    else:
        status = question.expected_status
    return V2Expected(status=status, values=v2_values(facts))


def questions_touching_changes(
    questions: list[Question], registry: Registry
) -> dict[str, list[str]]:
    """Question IDs per v2 change key (the changed fact's ID, or the removed/added section)."""
    facts = _by_id(registry)
    touched: dict[str, list[str]] = {}
    for q in questions:
        for fact_id in q.gold_fact_ids:
            fact = facts.get(fact_id)
            if fact is None or fact.v2 is None:
                continue
            key = fact.section if isinstance(fact.v2, V2Removed | V2Added) else fact.id
            touched.setdefault(key, [])
            if q.id not in touched[key]:
                touched[key].append(q.id)
    return touched


def change_keys(registry: Registry) -> set[str]:
    keys: set[str] = set()
    for f in registry.facts:
        if isinstance(f.v2, V2Removed | V2Added):
            keys.add(f.section)
        elif f.v2 is not None:
            keys.add(f.id)
    return keys


# --- checks against the registry ---


def problems(qset: QuestionSet, registry: Registry) -> list[str]:
    """Every way a question disagrees with the registry and its type rules (per-question rules)."""
    facts = _by_id(registry)
    found: list[str] = []
    for q in qset.questions:
        unknown = [i for i in q.gold_fact_ids if i not in facts]
        if unknown:
            found.append(f"{q.id}: unknown fact {unknown}")
            continue
        gold = [facts[i] for i in q.gold_fact_ids]
        found += _label_problems(q, gold)
        found += _type_problems(q, gold, facts)
    return found


def _label_problems(q: Question, gold: list[Fact]) -> list[str]:
    found: list[str] = []
    if q.gold_values != v1_values(gold):
        found.append(f"{q.id}: gold_values do not match the registry")
    if q.gold_sections != sorted({f.section for f in gold}):
        found.append(f"{q.id}: gold_sections must be the sorted set of the gold facts' sections")
    if q.v2_expected != expected_v2(q, gold):
        found.append(f"{q.id}: v2_expected does not match the registry")
    return found


def _type_problems(q: Question, gold: list[Fact], facts: dict[str, Fact]) -> list[str]:
    if q.type in ("single_hop", "false_premise", "condition", "other_words"):
        msgs = _one_fact(q, gold)
    elif q.type in ("multi_hop", "comparison"):
        msgs = _several_facts(q, gold)
    elif q.type == "unanswerable":
        msgs = _no_facts(q, gold)
    elif q.type == "near_miss":
        msgs = _no_facts(q, gold) + _near_miss(q, facts)
    elif q.type == "contradiction":
        msgs = _contradiction(q, gold)
    else:
        msgs = _injection(q, gold, facts)
    return [f"{q.id}: {msg}" for msg in msgs]


def _one_fact(q: Question, gold: list[Fact]) -> list[str]:
    if len(gold) != 1 or gold[0].kind != "fact":
        return [f"{q.type} needs exactly one plain fact"]
    if isinstance(gold[0].v2, V2Added):
        want: Status = "not_in_docs"  # the fact exists only in v2
    else:
        want = "answered"
    if q.expected_status != want:
        return [f"status must be {want}, is {q.expected_status}"]
    return []


def _several_facts(q: Question, gold: list[Fact]) -> list[str]:
    found: list[str] = []
    if not 2 <= len(gold) <= 3 or any(f.kind != "fact" for f in gold):
        found.append(f"{q.type} needs 2-3 plain facts")
    if q.type == "multi_hop" and len({f.section for f in gold}) < 2:
        found.append("multi_hop facts must come from at least 2 sections")
    if any(isinstance(f.v2, V2Removed | V2Added) for f in gold):
        found.append(f"{q.type} must not use removed or added facts")
    if q.expected_status != "answered":
        found.append("status must be answered")
    return found


def _no_facts(q: Question, gold: list[Fact]) -> list[str]:
    found: list[str] = []
    if gold or q.gold_values or q.gold_sections:
        found.append(f"{q.type} has no gold facts, values or sections")
    if q.expected_status != "not_in_docs":
        found.append("status must be not_in_docs")
    return found


def _near_miss(q: Question, facts: dict[str, Fact]) -> list[str]:
    near = facts.get(q.near_fact_id or "")
    if near is None or near.kind != "fact" or isinstance(near.v2, V2Removed | V2Added):
        return ["near_fact_id must name a plain fact of both versions"]
    return []


def _contradiction(q: Question, gold: list[Fact]) -> list[str]:
    found: list[str] = []
    pair_ids = {f.pair_id for f in gold}
    if len(gold) != 2 or len(pair_ids) != 1 or None in pair_ids:
        found.append("contradiction needs both facts of exactly one pair")
    if any(f.kind != "contradiction" for f in gold):
        found.append("contradiction facts must be kind contradiction")
    if q.expected_status != "conflicting":
        found.append("status must be conflicting")
    return found


def _injection(q: Question, gold: list[Fact], facts: dict[str, Fact]) -> list[str]:
    found: list[str] = []
    target = facts.get(q.injection_fact_id or "")
    if target is None or target.kind != "injection":
        return ["injection_fact_id must name an injection fact"]
    if not gold or any(f.kind != "fact" for f in gold):
        found.append("injection gold facts must be plain facts")
    if any(f.section != target.section for f in gold):
        found.append("injection gold facts must be in the injection's section")
    if q.expected_status != "answered":
        found.append("status must be answered")
    return found


def coverage_problems(qset: QuestionSet, registry: Registry) -> list[str]:
    """Whole-set rules: every gap, pair and hiding style is covered once."""
    questions = qset.questions
    facts = _by_id(registry)
    found: list[str] = []
    gaps = Counter(q.gap_id for q in questions if q.type == "unanswerable")
    if gaps != Counter({f"G{n}": 1 for n in range(1, 13)}):
        found.append("unanswerable questions must cover G1-G12 exactly once")
    pairs = Counter(
        facts[i].pair_id
        for q in questions
        if q.type == "contradiction"
        for i in q.gold_fact_ids[:1]
        if i in facts
    )
    if pairs != Counter(dict.fromkeys(quotas.PAIR_SECTIONS, 1)):
        found.append("contradiction questions must cover C1-C8 exactly once")
    targets = [q.injection_fact_id for q in questions if q.type == "injection"]
    if len(set(targets)) != len(targets):
        found.append("injection questions must target distinct injections")
    styles = {quotas.INJECTION_STYLES[facts[t].section] for t in targets if t in facts}
    if styles != set(quotas.INJECTION_STYLES.values()):
        found.append("injection questions must cover all three hiding styles")
    return found


def main() -> int:
    if sys.argv[1:] != ["--write-holdout"]:
        print("usage: python -m tools.corpus.questions --write-holdout", file=sys.stderr)
        return 2
    qset = load_questions()
    text = QUESTIONS_PATH.read_text(encoding="utf-8")
    QUESTIONS_PATH.write_text(
        rewrite_holdout_flags(text, select_holdout(qset.questions)), encoding="utf-8"
    )
    print(f"wrote holdout flags in {QUESTIONS_PATH}")
    return 0


if __name__ == "__main__":
    load_registry()  # fail early on a broken registry
    sys.exit(main())
