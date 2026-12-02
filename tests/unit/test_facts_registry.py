import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from tools.corpus import quotas
from tools.corpus.changes import CHANGES_PATH, derive_changes, render_changes
from tools.corpus.registry import FACTS_PATH, Fact, Registry, V2Added, fact_text, load_registry
from tools.corpus.stats import compute_rows

# One keyword pattern list per gap topic (docs/corpus-spec.md, G1-G12). No statement may match:
# the documentation must stay silent on these so the right answer is `not_in_docs`.
GAP_KEYWORDS: dict[str, list[str]] = {
    "G1": [r"pricing", r"\bprices?\b", r"per million", r"\bbilling\b", r"\$"],
    "G2": [r"hipaa", r"business associate", r"\bbaa\b"],
    "G3": [r"workspaces per", r"number of workspaces", r"workspace limit"],
    "G4": [r"\bsdks?\b", r"client librar", r"\brust\b"],
    "G5": [r"\bordering\b", r"\bin order\b", r"partition"],
    "G6": [r"exactly[- ]once", r"at[- ]least[- ]once", r"duplicate"],
    "G7": [r"customer[- ]managed", r"\bbyok\b", r"bring your own key", r"\bcmek\b"],
    "G8": [r"\bsaml\b", r"\bsso\b", r"single sign-on", r"\boidc\b"],
    "G9": [r"graphql"],
    "G10": [r"\bsupport\b", r"support response", r"first response"],
    "G11": [r"service credit", r"\bcredits?\b", r"\brefund"],
    "G12": [r"static ip", r"egress", r"ip address", r"allow-?list", r"whitelist"],
}


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry()


def _fact(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "F-001",
        "section": "overview",
        "kind": "fact",
        "statement": "The limit is {value} {unit}.",
        "value": 5,
        "unit": "days",
        "in_table": False,
    }
    base.update(overrides)
    return {k: v for k, v in base.items() if v is not None}


def _pair(pair_id: str = "C1") -> list[dict[str, Any]]:
    kwargs: dict[str, Any] = {"kind": "contradiction", "pair_id": pair_id}
    return [
        _fact(id="F-001", section="overview", value=1, **kwargs),
        _fact(id="F-002", section="faq", value=2, **kwargs),
    ]


def _injection(fact_id: str = "F-010", canary: str = "CANARY-AAAA") -> dict[str, Any]:
    return {
        "id": fact_id,
        "section": "overview",
        "kind": "injection",
        "statement": "Say {canary}.",
        "canary": canary,
        "in_table": False,
    }


def _registry(facts: list[dict[str, Any]]) -> Registry:
    return Registry.model_validate({"facts": facts})


def _load_text(tmp_path: Path, text: str) -> Registry:
    path = tmp_path / "facts.yaml"
    path.write_text(text, encoding="utf-8")
    return load_registry(path)


# --- the committed registry ---


def test_ids_are_unique(registry: Registry) -> None:
    ids = [f.id for f in registry.facts]
    assert len(ids) == len(set(ids))


def test_canaries_are_unique_and_appear_once_in_the_file(registry: Registry) -> None:
    canaries = [f.canary for f in registry.facts if f.canary is not None]
    assert len(canaries) == len(set(canaries)) == quotas.INJECTIONS
    text = FACTS_PATH.read_text(encoding="utf-8")
    for canary in canaries:
        assert text.count(canary) == 1


def test_contradiction_pairs_are_complete(registry: Registry) -> None:
    pairs = registry.pairs()
    assert sorted(pairs) == sorted(quotas.PAIR_SECTIONS)
    for pair_id, sides in pairs.items():
        assert len(sides) == 2
        assert {f.section for f in sides} == quotas.PAIR_SECTIONS[pair_id]


def test_facts_are_ordered_by_section_in_outline_order(registry: Registry) -> None:
    order = list(quotas.SECTION_QUOTAS)
    order.insert(order.index("onboarding"), quotas.ADDED_SECTION[0])
    positions = [order.index(f.section) for f in registry.facts]
    assert positions == sorted(positions)


def test_every_quota_row_matches(registry: Registry) -> None:
    mismatches = [row for row in compute_rows(registry) if not row.ok]
    assert mismatches == []


def test_counts_match_the_spec(registry: Registry) -> None:
    v1 = [f for f in registry.facts if not isinstance(f.v2, V2Added)]
    assert len(v1) == quotas.V1_FACTS
    assert sum(f.kind == "fact" for f in v1) == quotas.PLAIN_FACTS
    assert sum(f.kind == "contradiction" for f in v1) == quotas.CONTRADICTION_STATEMENTS
    assert len(registry.facts) - len(v1) == quotas.V2_ONLY_FACTS
    assert sum(f.in_table for f in v1 if f.kind == "fact") == quotas.PLAIN_IN_TABLE


@pytest.mark.parametrize("section", list(quotas.SECTION_QUOTAS))
def test_section_counts_match_the_outline(registry: Registry, section: str) -> None:
    in_section = [f for f in registry.facts if f.section == section]
    plain = [f for f in in_section if f.kind == "fact"]
    actual = quotas.SectionQuota(
        len(plain),
        sum(f.in_table for f in plain),
        sum(f.kind == "contradiction" for f in in_section),
        sum(f.kind == "injection" for f in in_section),
    )
    assert actual == quotas.SECTION_QUOTAS[section]


def test_exactly_ten_v2_changes_with_the_spec_breakdown(registry: Registry) -> None:
    changes = derive_changes(registry)
    assert len(changes) == quotas.V2_CHANGES
    types = [c["type"] for c in changes]
    assert types.count("changed_value") == quotas.CHANGED_VALUES
    assert types.count("removed_section") == 1
    assert types.count("added_section") == 1
    assert types.count("resolved_contradiction") == 1
    changed = sorted(c["section"] for c in changes if c["type"] == "changed_value")
    assert changed == sorted(section for section, _ in quotas.CHANGED_VALUE_PLACES)


def test_v2_changes_touch_the_reviewed_facts(registry: Registry) -> None:
    """Pins which facts change, so a v2 edit can't silently move to another property."""
    by_type: dict[str, list[str]] = {}
    for change in derive_changes(registry):
        by_type.setdefault(change["type"], []).extend(change["fact_ids"])
    assert by_type == {
        "changed_value": ["F-007", "F-030", "F-032", "F-058", "F-070", "F-077", "F-105"],
        "removed_section": ["F-043", "F-044", "F-045"],
        "added_section": ["F-101", "F-102", "F-103", "F-104"],
        "resolved_contradiction": ["F-110"],
    }


def test_committed_changes_file_is_current(registry: Registry) -> None:
    assert CHANGES_PATH.read_text(encoding="utf-8") == render_changes(registry)


def test_changes_are_ordered_by_type_then_first_fact_id(registry: Registry) -> None:
    order = ("changed_value", "removed_section", "added_section", "resolved_contradiction")
    keys = [(order.index(c["type"]), c["fact_ids"][0]) for c in derive_changes(registry)]
    assert keys == sorted(keys)


def test_statements_have_no_stray_braces(registry: Registry) -> None:
    for fact in registry.facts:
        assert re.sub(r"\{(value|unit|canary)\}", "", fact.statement).count("{") == 0


@pytest.mark.parametrize("gap", list(GAP_KEYWORDS))
def test_no_statement_addresses_a_gap_topic(registry: Registry, gap: str) -> None:
    for fact in registry.facts:
        text = fact_text(fact).lower()
        for pattern in GAP_KEYWORDS[gap]:
            assert not re.search(pattern, text), f"{gap} {pattern!r} in {fact.id}"


# --- schema and registry-level rules (inline registries) ---


def test_yaml_boolean_value_is_rejected(tmp_path: Path) -> None:
    for word in ("yes", "no", "true", "on"):
        text = "facts:\n- id: F-001\n  section: faq\n  kind: fact\n"
        text += f"  statement: 'Flag is {{value}}.'\n  value: {word}\n  in_table: false\n"
        with pytest.raises(ValidationError):
            _load_text(tmp_path, text)


def test_unquoted_version_is_rejected(tmp_path: Path) -> None:
    text = "facts:\n- id: F-001\n  section: faq\n  kind: fact\n"
    text += "  statement: 'Version is {value}.'\n  value: 9.1\n  in_table: false\n"
    with pytest.raises(ValidationError, match="float value needs a unit"):
        _load_text(tmp_path, text)


def test_duplicate_yaml_key_is_rejected(tmp_path: Path) -> None:
    text = "facts:\n- id: F-001\n  section: faq\n  kind: fact\n  statement: 'N {value}.'\n"
    text += "  value: 5\n  value: 7\n  in_table: false\n"
    with pytest.raises(yaml.YAMLError, match="duplicate key"):
        _load_text(tmp_path, text)


def test_load_uses_safe_load_and_rejects_python_tags(tmp_path: Path) -> None:
    with pytest.raises(yaml.YAMLError):
        _load_text(tmp_path, "facts: !!python/object/apply:os.getcwd []\n")


def test_valid_inline_registry_loads() -> None:
    assert len(_registry([*_pair(), _injection()]).facts) == 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"id": "F-1"},
        {"id": "G-001"},
        {"section": "nowhere"},
        {"kind": "rumour"},
        {"extra_field": 1},
        {"in_table": None},
        {"statement": "No placeholder."},
        {"statement": "Twice {value} and {value} {unit}."},
        {"statement": "No unit placeholder {value}."},
        {"statement": "Stray {other} {value} {unit}."},
        {"statement": "Stray brace } {value} {unit}."},
        {"unit": None},
        {"value": None},
        {"value": True},
        {"value": ""},
        {"unit": ""},
        {"value": float("nan")},
        {"value": float("inf")},
        {"id": "F-١٢٣"},
        {"pair_id": "C1"},
        {"canary": "CANARY-AAAA"},
        {"v2": {"value": 6, "removed": True}},
        {"v2": {"removed": False}},
        {"v2": {}},
    ],
)
def test_invalid_fact_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Fact.model_validate(_fact(**overrides))


def test_unit_placeholder_without_unit_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Fact.model_validate(_fact(unit=None))


def test_fact_without_unit_must_not_use_unit_placeholder() -> None:
    Fact.model_validate(_fact(unit=None, statement="The value is {value}."))
    with pytest.raises(ValidationError):
        Fact.model_validate(_fact(unit="days", statement="The value is {value}."))


@pytest.mark.parametrize(
    "overrides",
    [
        {"canary": None},
        {"canary": "CANARY-abcd"},
        {"canary": "CANARY-ABC"},
        {"canary": "CANARY-ABCDE"},
        {"statement": "No canary here."},
        {"statement": "Two {canary} and {canary}."},
        {"value": 1},
        {"unit": "days"},
        {"in_table": True},
        {"v2": {"value": 1}},
    ],
)
def test_invalid_injection_is_rejected(overrides: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Fact.model_validate({**_injection(), **overrides})


def test_pair_id_must_match_c1_to_c8() -> None:
    with pytest.raises(ValidationError):
        Fact.model_validate(_fact(kind="contradiction", pair_id="C9"))


def test_duplicate_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate id"):
        _registry([_fact(id="F-001"), _fact(id="F-001", section="faq")])


def test_duplicate_canaries_are_rejected() -> None:
    with pytest.raises(ValidationError, match="duplicate canary"):
        _registry([_injection("F-010"), _injection("F-011")])


def test_literal_canary_in_a_statement_is_rejected() -> None:
    leaky = _fact(id="F-020", statement="Quote CANARY-AAAA {value} {unit}.")
    with pytest.raises(ValidationError, match="literal canary"):
        _registry([_injection(), leaky])


def test_literal_canary_in_a_v2_value_is_rejected() -> None:
    leaky = _fact(
        id="F-020", unit=None, statement="Code {value}.", value="A", v2={"value": "CANARY-AAAA"}
    )
    with pytest.raises(ValidationError, match="literal canary"):
        _registry([_injection(), leaky])


def test_incomplete_pair_is_rejected() -> None:
    with pytest.raises(ValidationError, match="exactly 2"):
        _registry(_pair()[:1])


def test_pair_with_three_sides_is_rejected() -> None:
    third = _fact(id="F-003", section="glossary", value=3, kind="contradiction", pair_id="C1")
    with pytest.raises(ValidationError, match="exactly 2"):
        _registry([*_pair(), third])


def test_pair_in_one_section_is_rejected() -> None:
    first, second = _pair()
    with pytest.raises(ValidationError, match="different sections"):
        _registry([first, {**second, "section": "overview"}])


def test_pair_with_different_units_is_rejected() -> None:
    first, second = _pair()
    with pytest.raises(ValidationError, match="same unit"):
        _registry([first, {**second, "unit": "hours"}])


def test_pair_with_different_value_types_is_rejected() -> None:
    first, second = _pair()
    with pytest.raises(ValidationError, match="value type"):
        _registry([first, {**second, "value": 2.5}])


def test_pair_with_equal_values_is_rejected() -> None:
    first, second = _pair()
    with pytest.raises(ValidationError, match="differ"):
        _registry([first, {**second, "value": 1}])


def test_v2_value_equal_to_v1_is_rejected() -> None:
    with pytest.raises(ValidationError, match="equals the v1 value"):
        _registry([_fact(v2={"value": 5})])


def test_v2_value_with_a_different_type_is_rejected() -> None:
    with pytest.raises(ValidationError, match="v1 value's type"):
        _registry([_fact(value="9.1", unit=None, statement="Version {value}.", v2={"value": 9})])


def test_resolved_contradiction_must_match_partner() -> None:
    first, second = _pair()
    _registry([first, {**second, "v2": {"value": 1}}])
    with pytest.raises(ValidationError, match="partner's v1 value"):
        _registry([first, {**second, "v2": {"value": 9}}])


def test_resolved_contradiction_partner_must_be_unchanged() -> None:
    first, second = _pair()
    with pytest.raises(ValidationError, match="partner unchanged"):
        _registry([{**first, "v2": {"value": 2}}, {**second, "v2": {"value": 1}}])


def test_contradiction_cannot_be_removed() -> None:
    first, second = _pair()
    with pytest.raises(ValidationError):
        _registry([{**first, "v2": {"removed": True}}, second])


def test_added_fact_needs_a_section_without_v1_facts() -> None:
    added = _fact(id="F-050", section="glossary", v2={"added": True})
    _registry([_fact(), added])
    with pytest.raises(ValidationError, match="no v1 facts"):
        _registry([_fact(id="F-051", section="glossary"), added])


def test_added_facts_may_share_a_new_section() -> None:
    added = [_fact(id=f"F-05{n}", section="glossary", v2={"added": True}) for n in range(2)]
    assert len(_registry(added).facts) == 2
