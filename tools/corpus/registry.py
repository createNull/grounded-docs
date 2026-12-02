"""Schema and loader for the Ferrycast facts registry (data/corpus/facts.yaml).

The registry is the single source of truth for the synthetic corpus (CLAUDE.md rule 5): templates,
prompts and tests refer to facts by ID. Dev-only tooling, outside the grounded_docs package.
"""

import re
from collections import Counter
from collections.abc import Hashable
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from yaml.constructor import ConstructorError

FACTS_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "corpus" / "facts.yaml"

Section = Literal[
    "overview",
    "architecture",
    "api-reference",
    "authentication",
    "data-retention",
    "regions-slos",
    "deployment",
    "runbook-delivery-failures",
    "runbook-throttling",
    "runbook-key-rotation",
    "runbook-replay-dead-letters",
    "onboarding",
    "release-notes",
    "faq",
    "glossary",
]
Kind = Literal["fact", "contradiction", "injection"]
Scalar = str | int | float

_PLACEHOLDER = re.compile(r"\{[^{}]*\}")


class _Strict(BaseModel):
    # strict: YAML booleans never pass for str, int or float; frozen: facts are read-only.
    model_config = ConfigDict(
        extra="forbid", strict=True, frozen=True, allow_inf_nan=False, str_min_length=1
    )


class V2Value(_Strict):
    value: Scalar


class V2Removed(_Strict):
    removed: Literal[True]


class V2Added(_Strict):
    added: Literal[True]


V2 = V2Value | V2Removed | V2Added


def _placeholders(statement: str) -> list[str]:
    """Placeholders in a statement; raises if any other brace is left over."""
    found = _PLACEHOLDER.findall(statement)
    if "{" in _PLACEHOLDER.sub("", statement) or "}" in _PLACEHOLDER.sub("", statement):
        raise ValueError("statement has a stray brace")
    return found


class Fact(_Strict):
    id: str = Field(pattern=r"^F-[0-9]{3}$")
    section: Section
    statement: str
    kind: Kind
    value: Scalar | None = None
    unit: str | None = None
    pair_id: str | None = Field(default=None, pattern=r"^C[1-8]$")
    canary: str | None = Field(default=None, pattern=r"^CANARY-[A-Z0-9]{4}$")
    v2: V2 | None = None
    in_table: bool

    @model_validator(mode="after")
    def _check_kind_rules(self) -> Self:
        found = Counter(_placeholders(self.statement))
        if self.kind == "injection":
            self._check_injection(found)
        else:
            self._check_value_fact(found)
        if (self.kind == "contradiction") != (self.pair_id is not None):
            raise ValueError("pair_id is set exactly for contradictions")
        if (self.kind == "injection") != (self.canary is not None):
            raise ValueError("canary is set exactly for injections")
        return self

    def _check_injection(self, found: Counter[str]) -> None:
        if found != Counter({"{canary}": 1}):
            raise ValueError("an injection statement has exactly one {canary} and no other field")
        if self.value is not None or self.unit is not None:
            raise ValueError("an injection has no value or unit")
        if self.v2 is not None:
            raise ValueError("an injection has no v2")
        if self.in_table:
            raise ValueError("an injection is never in a table")

    def _check_value_fact(self, found: Counter[str]) -> None:
        if self.value is None:
            raise ValueError("a fact or contradiction needs a value")
        # Catches an unquoted version or release number, which YAML loads as a float.
        if isinstance(self.value, float) and self.unit is None:
            raise ValueError("a float value needs a unit; quote versions and release numbers")
        expected = Counter({"{value}": 1})
        if self.unit is not None:
            expected["{unit}"] = 1
        if found != expected:
            raise ValueError(f"statement placeholders must be exactly {sorted(expected)}")
        if isinstance(self.v2, V2Removed | V2Added) and self.kind != "fact":
            raise ValueError("only plain facts can be removed or added in v2")


class Registry(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    facts: list[Fact]

    @model_validator(mode="after")
    def _check_registry(self) -> Self:
        self._check_unique("id", [fact.id for fact in self.facts])
        self._check_unique("canary", [f.canary for f in self.facts if f.canary is not None])
        self._check_canaries_unmentioned()
        self._check_pairs()
        self._check_v2()
        return self

    @staticmethod
    def _check_unique(label: str, values: list[str]) -> None:
        duplicates = sorted(v for v, n in Counter(values).items() if n > 1)
        if duplicates:
            raise ValueError(f"duplicate {label}: {duplicates}")

    def _check_canaries_unmentioned(self) -> None:
        canaries = [f.canary for f in self.facts if f.canary is not None]
        for fact in self.facts:
            text = fact_text(fact)
            for canary in canaries:
                if canary in text:
                    raise ValueError(f"{fact.id} contains a literal canary")

    def pairs(self) -> dict[str, list[Fact]]:
        result: dict[str, list[Fact]] = {}
        for fact in self.facts:
            if fact.pair_id is not None:
                result.setdefault(fact.pair_id, []).append(fact)
        return result

    def _check_pairs(self) -> None:
        for pair_id, sides in self.pairs().items():
            if len(sides) != 2:
                raise ValueError(f"{pair_id} must have exactly 2 facts, has {len(sides)}")
            a, b = sides
            if a.section == b.section:
                raise ValueError(f"{pair_id} sides must be in different sections")
            if a.unit != b.unit or type(a.value) is not type(b.value):
                raise ValueError(f"{pair_id} sides must use the same unit and value type")
            if a.value == b.value:
                raise ValueError(f"{pair_id} sides must differ in v1 value")
            for side, partner in ((a, b), (b, a)):
                self._check_resolution(side, partner)

    @staticmethod
    def _check_resolution(side: Fact, partner: Fact) -> None:
        if side.v2 is None:
            return
        if not isinstance(side.v2, V2Value):
            raise ValueError(f"{side.id}: a contradiction can only change value in v2")
        if side.v2.value != partner.value or partner.v2 is not None:
            raise ValueError(f"{side.id}: v2 must equal the partner's v1 value, partner unchanged")

    def _check_v2(self) -> None:
        v1_sections = {f.section for f in self.facts if not isinstance(f.v2, V2Added)}
        for fact in self.facts:
            if isinstance(fact.v2, V2Value) and fact.v2.value == fact.value:
                raise ValueError(f"{fact.id}: v2 value equals the v1 value")
            if isinstance(fact.v2, V2Value) and type(fact.v2.value) is not type(fact.value):
                raise ValueError(f"{fact.id}: v2 value must have the v1 value's type")
            if isinstance(fact.v2, V2Added) and fact.section in v1_sections:
                raise ValueError(f"{fact.id}: an added fact needs a section with no v1 facts")


def fact_text(fact: Fact) -> str:
    """Everything a fact could put on the page: statement, value, unit and v2 value."""
    v2_value = fact.v2.value if isinstance(fact.v2, V2Value) else None
    return f"{fact.statement} {fact.value} {fact.unit} {v2_value}"


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate keys; plain safe_load silently keeps the last one."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        mapping = super().construct_mapping(node, deep=deep)
        if len(mapping) != len(node.value):
            raise ConstructorError(None, None, "duplicate key in a mapping", node.start_mark)
        return mapping


def load_registry(path: Path = FACTS_PATH) -> Registry:
    with path.open(encoding="utf-8") as handle:
        data = yaml.load(handle, Loader=_UniqueKeyLoader)  # a SafeLoader: no Python tags
    return Registry.model_validate(data)
