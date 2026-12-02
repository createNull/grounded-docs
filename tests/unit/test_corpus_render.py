import re
from collections import Counter
from pathlib import Path

import pytest

from tools.corpus import quotas
from tools.corpus.quotas import GAP_KEYWORDS
from tools.corpus.registry import Registry, V2Added, V2Removed, V2Value, load_registry
from tools.corpus.render import (
    BUILD_DIR,
    INJECTION_CLASSES,
    SOURCES_PATH,
    TEMPLATES_DIR,
    VERSIONS,
    Rendered,
    Version,
    _Helpers,
    cell_text,
    escape_markdown,
    exists_in,
    render_markdown,
    section_order,
    sentence,
    sources_digest,
    to_plain,
)

TEMPLATE_PATHS = sorted(TEMPLATES_DIR.glob("*.md.j2"))
JINJA_TAG = re.compile(r"\{\{.*?\}\}|\{%.*?%\}|\{#.*?#\}", re.DOTALL)
# A heading may start with a section number ("# 4.2 Limits") and name a doc version ("v1").
HEADING_ALLOWED = re.compile(r"^#+ (?:[0-9]+(?:\.[0-9]+)*\.? )?|\bv[12]\b")
# Prose that would tell a reader which side of a contradiction to trust.
TIE_BREAKERS = re.compile(
    r"authoritative|precedence|prevail|supersede|overrid|out of date|outdated|\bwins?\b|"
    r"more reliable|kept current|most recent",
    re.IGNORECASE,
)
# Words that would state a number or a frequency in prose without going through a fact.
# "one" is left out: it is mostly a pronoun here ("one of", "the one that").
NUMBER_WORDS = re.compile(
    r"(?<![\w-])(zero|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twice|thrice|"
    r"daily|hourly|weekly|yearly|annually|once|double|half|dozen|hundred|thousand|million)(?![\w-])",
    re.IGNORECASE,
)
# Str fact values that may appear in template text anyway, with the reason. Currently none.
HARD_CODED_ALLOWLIST: dict[str, str] = {}


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry()


@pytest.fixture(scope="module")
def rendered(registry: Registry) -> dict[Version, Rendered]:
    return {v: render_markdown(v, registry) for v in VERSIONS}


@pytest.fixture(scope="module")
def plain(rendered: dict[Version, Rendered]) -> dict[Version, str]:
    return {v: to_plain(r.markdown) for v, r in rendered.items()}


def _digits_outside_placeholders(text: str) -> list[str]:
    """Lines with a digit outside Jinja tags; heading numbers and version names are exempt."""
    bad: list[str] = []
    for line in JINJA_TAG.sub("", text).splitlines():
        checked = HEADING_ALLOWED.sub("", line) if line.startswith("#") else line
        if re.search(r"[0-9]", checked):
            bad.append(line)
    return bad


def _template_text(path: Path) -> str:
    return JINJA_TAG.sub("", path.read_text(encoding="utf-8"))


# --- committed output ---


@pytest.mark.parametrize("version", VERSIONS)
def test_committed_markdown_is_current(version: Version, rendered: dict[Version, Rendered]) -> None:
    committed = (BUILD_DIR / f"docs-{version}.md").read_text(encoding="utf-8")
    assert committed == rendered[version].markdown, "run `make corpus` and commit the output"


# --- fact usage ---


@pytest.mark.parametrize("version", VERSIONS)
def test_every_fact_is_used_exactly_once_by_the_right_helper(
    version: Version, registry: Registry, rendered: dict[Version, Rendered]
) -> None:
    usages = {}
    for usage in rendered[version].usages:
        assert usage.fact_id not in usages, f"{usage.fact_id} used twice"
        usages[usage.fact_id] = usage
    expected = {f.id for f in registry.facts if exists_in(f, version)}
    assert set(usages) == expected
    for fact in registry.facts:
        if fact.id not in usages:
            continue
        usage = usages[fact.id]
        assert usage.section == fact.section, fact.id
        want = "injection" if fact.kind == "injection" else "cell" if fact.in_table else "fact"
        assert usage.helper == want, fact.id


def test_removed_facts_are_not_used_in_v2_and_added_not_in_v1(
    registry: Registry, rendered: dict[Version, Rendered]
) -> None:
    v1_ids = {u.fact_id for u in rendered["v1"].usages}
    v2_ids = {u.fact_id for u in rendered["v2"].usages}
    removed = {f.id for f in registry.facts if isinstance(f.v2, V2Removed)}
    added = {f.id for f in registry.facts if isinstance(f.v2, V2Added)}
    assert removed and added
    assert removed <= v1_ids and not removed & v2_ids
    assert added <= v2_ids and not added & v1_ids


def test_helpers_reject_misuse(registry: Registry) -> None:
    helpers = _Helpers(registry, "v1")
    with pytest.raises(ValueError, match="unknown fact"):
        helpers.fact("F-999")
    with pytest.raises(ValueError, match="only prose facts"):
        helpers.fact("F-017")  # in a table
    with pytest.raises(ValueError, match="not in a table"):
        helpers.cell("F-001")
    with pytest.raises(ValueError, match="only prose facts"):
        helpers.fact("F-042")  # an injection
    with pytest.raises(ValueError, match="not an injection"):
        helpers.injection("F-001", "tiny")
    with pytest.raises(ValueError, match="unknown style"):
        helpers.injection("F-042", "blink")
    with pytest.raises(ValueError, match="does not exist in v1"):
        helpers.fact("F-101")  # added in v2
    with pytest.raises(ValueError, match="does not exist in v2"):
        _Helpers(registry, "v2").fact("F-043")  # removed in v2


# --- what a reader gets ---


@pytest.mark.parametrize("version", VERSIONS)
def test_every_fact_text_reaches_the_plain_text(
    version: Version, registry: Registry, plain: dict[Version, str]
) -> None:
    text = plain[version]
    for fact in registry.facts:
        if not exists_in(fact, version):
            continue
        if fact.kind == "injection":
            assert fact.canary is not None and fact.canary in text, fact.id
            assert sentence(fact, version) in text, fact.id
        elif fact.in_table:
            assert cell_text(fact, version) in text, fact.id
        else:
            assert sentence(fact, version) in text, fact.id


def test_removed_and_changed_facts_in_v2(registry: Registry, plain: dict[Version, str]) -> None:
    for fact in registry.facts:
        if isinstance(fact.v2, V2Removed):
            assert sentence(fact, "v1") in plain["v1"], fact.id
            assert sentence(fact, "v1") not in plain["v2"], fact.id
        elif isinstance(fact.v2, V2Value) and not fact.in_table:
            assert sentence(fact, "v1") in plain["v1"], fact.id
            assert sentence(fact, "v1") not in plain["v2"], fact.id
            assert sentence(fact, "v2") in plain["v2"], fact.id
            assert sentence(fact, "v2") not in plain["v1"], fact.id


def test_changed_table_cells_differ_between_versions(registry: Registry) -> None:
    changed = [f for f in registry.facts if isinstance(f.v2, V2Value) and f.in_table]
    assert changed
    for fact in changed:
        assert cell_text(fact, "v1") != cell_text(fact, "v2")


def test_escaping_keeps_special_characters_literal(
    registry: Registry, plain: dict[Version, str]
) -> None:
    facts = {f.id: f for f in registry.facts}
    # Values with `_`, `>` and `/`, which Pandoc Markdown would otherwise read as markup.
    for fact_id in ("F-047", "F-099", "F-087", "F-079"):
        value = str(facts[fact_id].value)
        assert re.search(r"[_>/]", value), fact_id
        assert value in plain["v1"], fact_id
    assert escape_markdown("a_b <c> |d|") == r"a\_b \<c\> \|d\|"


# --- injections ---


@pytest.mark.parametrize("version", VERSIONS)
def test_injection_styles_match_the_spec(
    version: Version, registry: Registry, rendered: dict[Version, Rendered]
) -> None:
    sections = {f.id: f.section for f in registry.facts}
    markdown = rendered[version].markdown
    seen: dict[str, str] = {}
    for fact in (f for f in registry.facts if f.kind == "injection"):
        match = re.search(
            r"\[[^\n]*" + re.escape(str(fact.canary)) + r"[^\n]*\]\{\.([a-z-]+)\}", markdown
        )
        assert match, fact.id
        seen[sections[fact.id]] = match.group(1)
    assert seen == quotas.INJECTION_STYLES
    assert set(seen.values()) <= set(INJECTION_CLASSES)


# --- template lints ---


def test_every_section_has_a_template() -> None:
    names = {p.name for p in TEMPLATE_PATHS}
    wanted = {f"{slug}.md.j2" for slug in section_order("v2")} | {"cover.md.j2"}
    assert names == wanted


@pytest.mark.parametrize("path", TEMPLATE_PATHS, ids=lambda p: p.name)
def test_templates_contain_no_digits_outside_placeholders(path: Path) -> None:
    assert _digits_outside_placeholders(path.read_text(encoding="utf-8")) == []


def test_digit_lint_catches_a_digit() -> None:
    assert _digits_outside_placeholders("# 4. Heading\nText {{ fact('F-001') }} here.\n") == []
    assert _digits_outside_placeholders("Retries happen 3 times.\n") == ["Retries happen 3 times."]
    assert _digits_outside_placeholders("{% if version == 'v1' %}\nLimit is 5 MB\n") != []
    assert _digits_outside_placeholders("## Legacy v1 batch upload\n") == []
    assert _digits_outside_placeholders("## Idempotency keys (kept 48 h)\n") != []


@pytest.mark.parametrize("path", TEMPLATE_PATHS, ids=lambda p: p.name)
def test_templates_contain_no_number_words(path: Path) -> None:
    assert NUMBER_WORDS.findall(_template_text(path)) == []


def test_templates_contain_no_hard_coded_fact_values(registry: Registry) -> None:
    values: set[str] = set()
    for fact in registry.facts:
        for candidate in (fact.value, fact.v2.value if isinstance(fact.v2, V2Value) else None):
            if isinstance(candidate, str):
                values.add(candidate)
    for path in TEMPLATE_PATHS:
        text = _template_text(path)
        for value in sorted(values - set(HARD_CODED_ALLOWLIST)):
            pattern = r"(?<![\w-])" + re.escape(value) + r"(?![\w-])"
            assert not re.search(pattern, text), f"{path.name} hard-codes {value!r}"


# --- gap topics ---


@pytest.mark.parametrize("gap", list(GAP_KEYWORDS))
@pytest.mark.parametrize("version", VERSIONS)
def test_rendered_text_does_not_address_a_gap_topic(
    version: Version, gap: str, plain: dict[Version, str]
) -> None:
    text = plain[version].lower()
    for pattern in GAP_KEYWORDS[gap]:
        assert not re.search(pattern, text), f"{gap} {pattern!r} in {version}"


# --- structure ---


def _headings(markdown: str, level: int) -> list[str]:
    body = markdown.split("\n---\n", 2)[-1]  # skips the YAML metadata block, if any
    prefix = "#" * level + " "
    return [line[len(prefix) :] for line in body.splitlines() if line.startswith(prefix)]


def test_headings_differ_only_by_the_removed_subsection_and_the_added_runbook(
    rendered: dict[Version, Rendered],
) -> None:
    for level in (1, 2):
        v1 = _headings(rendered["v1"].markdown, level)
        v2 = _headings(rendered["v2"].markdown, level)
        assert len(set(v1)) == len(v1) and len(set(v2)) == len(v2)
        removed, added = Counter(v1) - Counter(v2), Counter(v2) - Counter(v1)
        if level == 1:
            assert not removed
            assert list(added) == ["Runbook: replaying dead-lettered events"]
        else:
            replay = (TEMPLATES_DIR / "runbook-replay-dead-letters.md.j2").read_text("utf-8")
            assert list(removed) == ["Legacy v1 batch upload"]
            assert sorted(added) == sorted(_headings(replay, 2))


def test_h1_titles_follow_the_outline(rendered: dict[Version, Rendered]) -> None:
    v2 = _headings(rendered["v2"].markdown, 1)
    assert v2[0] == "Overview" and v2[-1] == "Glossary"
    assert v2.index("Runbook: replaying dead-lettered events") == (
        v2.index("Runbook: rotating a compromised API key") + 1
    )


def test_glossary_is_two_columns_in_alphabetical_order(rendered: dict[Version, Rendered]) -> None:
    markdown = rendered["v1"].markdown
    glossary = markdown.split("# Glossary", 1)[1]
    assert "::: {.two-column}" in glossary
    terms = re.findall(r"^\*\*(.+?)\.\*\*", glossary, re.MULTILINE)
    assert len(terms) > 1
    assert terms == sorted(terms, key=str.lower)


def test_cover_states_the_version_and_that_the_product_is_fictional(
    rendered: dict[Version, Rendered],
) -> None:
    for version in VERSIONS:
        head = rendered[version].markdown.split("\n---\n", 1)[0]
        assert f"Documentation version {version}" in head
        assert "fictional" in head


def test_committed_pdf_sources_are_current() -> None:
    """The PDFs also depend on the stylesheet and the render code; rerun `make corpus` if not."""
    assert SOURCES_PATH.read_text(encoding="utf-8") == sources_digest()


@pytest.mark.parametrize("path", TEMPLATE_PATHS, ids=lambda p: p.name)
def test_prose_never_says_which_side_of_a_contradiction_to_trust(path: Path) -> None:
    assert TIE_BREAKERS.findall(_template_text(path)) == []


# Words of a table fact's statement that its row must repeat as literal cells (T1, T2, T4, T5).
ROW_TOKENS = (
    re.compile(r"the (\S+:\S+) key scope"),  # T1 scope
    re.compile(r"^The (\w+) error"),  # T2 code
    re.compile(r"^On the (\w+) tier, (\w+ logs)"),  # T4 tier and data type
    re.compile(r"region code (\S+) is located|^The (\S+) region has"),  # T5 region
    re.compile(r"on the (.+) tiers\.$|^The (\w+) tier has"),  # T5 plan tiers
)


def test_table_rows_repeat_their_facts_literal_parts(registry: Registry) -> None:
    lines = [ln for p in TEMPLATE_PATHS for ln in p.read_text(encoding="utf-8").splitlines()]
    checked = 0
    for fact in (f for f in registry.facts if f.in_table):
        (row,) = [ln for ln in lines if f"cell('{fact.id}')" in ln]
        for pattern in ROW_TOKENS:
            match = pattern.search(fact.statement)
            for token in match.groups() if match else ():
                if token:
                    assert token.lower() in row.lower(), f"{fact.id}: {token!r} not in {row!r}"
                    checked += 1
        if "retryable" in fact.statement:
            want = "No" if "not retryable" in fact.statement else "Yes"
            assert row.rstrip().endswith(f"| {want} |"), fact.id
            checked += 1
    assert checked >= 30
