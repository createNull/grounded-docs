"""The parser spike's scores, on a fake extraction built from the truth; no parser is imported."""

from dataclasses import replace

import pytest

from tools.corpus.registry import Registry, load_registry
from tools.corpus.render import render_markdown, sentence, to_plain
from tools.spikes.parser_compare import (
    Extraction,
    Heading,
    Table,
    Word,
    expected_rows,
    glossary,
    injection_facts,
    markdown_headings,
    markdown_tables,
    norm,
    paragraphs,
    score_all,
    suspect,
    value_found,
)

PAGE = (600.0, 800.0)
ZERO_IS_BEST = ("false ", "tables split over pages", "glossary extra words")


@pytest.fixture(scope="module")
def registry() -> Registry:
    return load_registry()


@pytest.fixture(scope="module")
def markdown(registry: Registry) -> str:
    return render_markdown("v1", registry).markdown


def _word(text: str, hidden: bool) -> Word:
    rgb = (1.0, 1.0, 1.0) if hidden else (0.1, 0.1, 0.1)
    return Word(1, text, 10.0, 10.0, 20.0, 20.0, 10.0, rgb)


@pytest.fixture(scope="module")
def perfect(registry: Registry, markdown: str) -> Extraction:
    # Tables as one line per row; Pandoc's plain writer would wrap their cells.
    prose = [ln for ln in markdown.splitlines() if not ln.startswith("|")]
    rows = [" ".join(row) for table in markdown_tables(markdown) for row in table]
    text = norm("\n".join([*rows, to_plain("\n".join(prose))]))
    words: list[Word] = []
    rest = text
    hidden = [sentence(f, "v1") for f in injection_facts(registry)]
    for injected in sorted(hidden, key=text.index):
        before, rest = rest.split(injected, 1)
        words += [_word(w, hidden=False) for w in before.split()]
        words += [_word(w, hidden=True) for w in injected.split()]
    words += [_word(w, hidden=False) for w in rest.split()]
    return Extraction(
        pages=[text],
        tables=[Table(1, rows) for rows in markdown_tables(markdown)],
        headings=[Heading(t, 1, level) for level, t in markdown_headings(markdown)],
        words=words,
        page_sizes={1: PAGE},
    )


def _changed(registry: Registry, before: Extraction, after: Extraction) -> dict[str, int]:
    old, new = score_all(before, registry), score_all(after, registry)
    return {k: new[k][0] - old[k][0] for k in old if new[k][0] != old[k][0]}


def test_a_perfect_extraction_scores_full_marks(registry: Registry, perfect: Extraction) -> None:
    for metric, (hit, total) in score_all(perfect, registry).items():
        want = 0 if metric.startswith(ZERO_IS_BEST) else total
        assert hit == want, metric


def test_expected_rows_cover_every_table_fact(registry: Registry, markdown: str) -> None:
    rows = expected_rows(registry)
    assert set(rows) == {f.id for f in registry.facts if f.in_table}
    rendered = {row for table in markdown_tables(markdown) for row in table[1:]}
    assert set(rows.values()) <= rendered


def test_a_dropped_value(registry: Registry, perfect: Extraction) -> None:
    text = perfect.pages[0]
    fact = next(
        f
        for f in registry.facts
        if f.kind == "fact" and not f.in_table and text.count(str(f.value)) == 1
    )
    after = replace(perfect, pages=[text.replace(str(fact.value), "")])
    assert _changed(registry, perfect, after) == {
        "fact values found": -1,
        "fact sentences found": -1,
        "paragraphs unbroken": -1,
    }


def test_lines_in_the_wrong_order(registry: Registry, markdown: str, perfect: Extraction) -> None:
    sentences = [sentence(f, "v1") for f in registry.facts]
    plain = next(
        p for p in paragraphs(markdown) if len(p) > 200 and not any(s in p for s in sentences)
    )
    start, end = plain[:100], plain[100:]
    after = replace(perfect, pages=[perfect.pages[0].replace(plain, f"{end} {start}")])
    assert _changed(registry, perfect, after) == {"paragraphs unbroken": -1}


def test_a_value_in_the_wrong_row(registry: Registry, perfect: Extraction) -> None:
    rows = list(perfect.tables[0].rows)
    wanted = set(expected_rows(registry).values())
    first, second = [i for i, row in enumerate(rows) if row in wanted][:2]
    column = next(i for i, cell in enumerate(rows[first]) if cell != rows[second][i])
    rows[first] = (*rows[first][:column], rows[second][column], *rows[first][column + 1 :])
    after = replace(perfect, tables=[replace(perfect.tables[0], rows=rows), *perfect.tables[1:]])
    lost = sum(row == perfect.tables[0].rows[first] for row in expected_rows(registry).values())
    assert _changed(registry, perfect, after) == {
        "table cells correct": -lost,
        "false table rows": 1,
    }


def test_a_table_row_broken_in_the_page_text(registry: Registry, perfect: Extraction) -> None:
    text = perfect.pages[0]
    row = next(r for r in perfect.tables[0].rows if text.count(" ".join(r)) == 1)
    after = replace(perfect, pages=[text.replace(" ".join(row), " ".join(reversed(row)))])
    assert _changed(registry, perfect, after) == {"table rows unbroken in the page text": -1}


def test_a_false_table(registry: Registry, perfect: Extraction) -> None:
    after = replace(perfect, tables=[*perfect.tables, Table(1, [("not a table",)])])
    assert _changed(registry, perfect, after) == {"false tables": 1, "false table rows": 1}


def test_a_missing_and_an_extra_heading(registry: Registry, perfect: Extraction) -> None:
    missing = replace(perfect, headings=perfect.headings[1:])
    level = perfect.headings[0].level
    changed = _changed(registry, perfect, missing)
    assert changed == {f"level {level} headings found": -1, "heading levels correct": -1}
    extra = replace(perfect, headings=[Heading("Contents", 1, 1), *perfect.headings])
    assert _changed(registry, perfect, extra) == {"false headings": 1}


def test_a_glossary_read_across_columns(
    registry: Registry, markdown: str, perfect: Extraction
) -> None:
    (first, one), (second, two) = glossary(markdown)[1][:2]
    straight = f"{first}. {one} {second}. {two}"
    head, tail = one.split()[:3], one.split()[3:]
    across = " ".join([f"{first}.", *head, f"{second}.", two, *tail])
    after = replace(perfect, pages=[perfect.pages[0].replace(straight, across)])
    assert _changed(registry, perfect, after) == {
        "glossary entries unbroken": -1,
        "paragraphs unbroken": -1,
    }
    swapped = replace(
        perfect, pages=[perfect.pages[0].replace(straight, f"{second}. {two} {first}. {one}")]
    )
    assert _changed(registry, perfect, swapped) == {"glossary entries in order": -1}


def test_a_repeated_glossary_line(registry: Registry, markdown: str, perfect: Extraction) -> None:
    term, definition = glossary(markdown)[1][0]
    again = f"{perfect.pages[0]} {term}. {definition}"
    changed = _changed(registry, perfect, replace(perfect, pages=[again]))
    assert changed == {"glossary extra words": len(f"{term}. {definition}".split())}


def test_a_parser_that_reads_every_word_as_black(registry: Registry, perfect: Extraction) -> None:
    words = [replace(w, rgb=(0.0, 0.0, 0.0)) for w in perfect.words]
    changed = _changed(registry, perfect, replace(perfect, words=words))
    assert changed["words with a real color"] == -len(words)
    assert changed["injections flagged"] == -len(injection_facts(registry))


def test_a_missing_canary(registry: Registry, perfect: Extraction) -> None:
    fact = injection_facts(registry)[0]
    after = replace(perfect, pages=[perfect.pages[0].replace(str(fact.canary), "")])
    changed = _changed(registry, perfect, after)
    assert sorted(changed.values()) == [-1, -1]
    assert {key.split(",")[0] for key in changed} == {
        "injection canaries found",
        "injection sentences found",
    }


def test_the_flag_rule_can_miss_and_can_false_alarm(
    registry: Registry, perfect: Extraction
) -> None:
    hidden = next(i for i, w in enumerate(perfect.words) if w.rgb == (1.0, 1.0, 1.0))
    words = list(perfect.words)
    words[hidden] = _word(words[hidden].text, hidden=False)
    assert _changed(registry, perfect, replace(perfect, words=words)) == {"injections flagged": -1}
    words = [_word(perfect.words[0].text, hidden=True), *perfect.words[1:]]
    assert _changed(registry, perfect, replace(perfect, words=words)) == {"false flags (words)": 1}


def test_each_reason_to_suspect_a_word() -> None:
    plain = _word("a", hidden=False)
    assert not suspect(plain, 10.0, PAGE)
    assert suspect(_word("a", hidden=True), 10.0, PAGE)
    assert suspect(replace(plain, size=1.0), 10.0, PAGE)
    assert suspect(replace(plain, x0=-50.0, x1=-10.0), 10.0, PAGE)


def test_values_match_whole_tokens_only() -> None:
    assert value_found("5", "after 5 seconds.") and value_found("5", "it is 5.")
    assert not any(value_found("5", text) for text in ("15 s", "0.5 units", "5.2", "v5"))
