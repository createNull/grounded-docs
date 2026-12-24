"""T2.1 spike: score pdfplumber and Docling on the corpus PDF, with the facts registry as truth.

Usage: uv run --with pdfplumber --with docling python -m tools.spikes.parser_compare [--dump DIR]

Both libraries are ephemeral dependencies, imported inside their adapters only. Every adapter
returns an `Extraction`; the scoring functions see nothing else.
"""

import argparse
import difflib
import importlib.metadata
import platform
import re
import statistics
import time
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

from tools.corpus.registry import Fact, Registry, load_registry
from tools.corpus.render import BUILD_DIR, exists_in, render_markdown, sentence, to_plain

PDF_PATH = BUILD_DIR / "docs-v1.pdf"
WHITE_LEVEL = 0.95  # every color channel at or above this counts as the page background
SMALL_RATIO = 0.5  # smaller than this share of the median word size counts as "very small"

Row = tuple[str, ...]


@dataclass(frozen=True)
class Word:
    page: int
    text: str
    x0: float
    top: float
    x1: float
    bottom: float
    size: float | None
    rgb: tuple[float, ...] | None  # channels scaled to 0..1, additive (1 is white)


@dataclass(frozen=True)
class Heading:
    text: str
    page: int
    level: int | None


@dataclass(frozen=True)
class Table:
    page: int
    rows: list[Row]


@dataclass(frozen=True)
class Extraction:
    pages: list[str]  # text of each page, in the parser's reading order
    tables: list[Table]
    headings: list[Heading]
    words: list[Word]
    page_sizes: dict[int, tuple[float, float]] = field(default_factory=dict)


def norm(text: str) -> str:
    return " ".join(text.split())


def unescape(text: str) -> str:
    return re.sub(r"\\(.)", r"\1", text)


# --- truth, from the registry and the rendered Markdown ---


def _cells(line: str) -> Row:
    return tuple(norm(unescape(c)) for c in re.split(r"(?<!\\)\|", line.strip())[1:-1])


def markdown_tables(markdown: str) -> list[list[Row]]:
    """Each table as header row followed by data rows (the separator line is dropped)."""
    blocks = re.findall(r"(?:^\|.*\n)+", markdown, re.MULTILINE)
    return [[_cells(ln) for i, ln in enumerate(b.splitlines()) if i != 1] for b in blocks]


def expected_rows(registry: Registry) -> dict[str, Row]:
    """The rendered row of each v1 table fact, found by a second render with marked values."""
    marks = {f.id: f"QZ{f.id}QZ" for f in registry.facts if f.in_table and exists_in(f, "v1")}
    facts = [
        f.model_copy(update={"value": marks[f.id]}) if f.id in marks else f for f in registry.facts
    ]
    marked = render_markdown("v1", registry.model_copy(update={"facts": facts})).markdown
    truth = render_markdown("v1", registry).markdown.splitlines()
    result: dict[str, Row] = {}
    for fact_id, mark in marks.items():
        (index,) = [i for i, line in enumerate(marked.splitlines()) if mark in line]
        result[fact_id] = _cells(truth[index])
    return result


def markdown_headings(markdown: str) -> list[tuple[int, str]]:
    body = markdown.split("\n---\n", 2)[-1]
    found = re.findall(r"^(#{1,2}) (.+)$", body, re.MULTILINE)
    return [(len(marks), norm(unescape(text))) for marks, text in found]


def paragraphs(markdown: str) -> list[str]:
    """The visible prose of the body: no headings, tables or injections, and no list markers."""
    body = markdown.split("\n---\n", 2)[-1]
    prose = "\n".join(ln for ln in body.splitlines() if not re.match(r"[|#]|.*\]\{\.", ln))
    lines = (norm(re.sub(r"^\s*(-|\d+\.)\s+", "", ln)) for ln in to_plain(prose).splitlines())
    return [line for line in lines if line]


def glossary(markdown: str) -> tuple[str, list[tuple[str, str]]]:
    """The glossary's intro paragraph and its (term, definition) entries."""
    body = markdown.split("\n# Glossary\n", 1)[1]
    intro = body.strip().splitlines()[0]
    entries = re.findall(r"^\*\*(.+?)\.\*\* (.+)$", body, re.MULTILINE)
    return norm(unescape(intro)), [(unescape(t), norm(unescape(d))) for t, d in entries]


# --- scores ---


def value_found(value: str, text: str) -> bool:
    """On token boundaries: not inside a word or a longer decimal number."""
    pattern = rf"(?<!\w)(?<!\d[.,]){re.escape(value)}(?!\w)(?![.,]\d)"
    return re.search(pattern, text) is not None


def score_values(extraction: Extraction, registry: Registry) -> dict[str, tuple[int, int]]:
    text = norm(" ".join(extraction.pages))
    facts = [f for f in registry.facts if f.kind != "injection" and exists_in(f, "v1")]
    prose = [f for f in facts if not f.in_table]
    return {
        "fact values found": (sum(value_found(str(f.value), text) for f in facts), len(facts)),
        "fact sentences found": (sum(norm(sentence(f, "v1")) in text for f in prose), len(prose)),
    }


def score_paragraphs(extraction: Extraction, markdown: str) -> dict[str, tuple[int, int]]:
    text = norm(" ".join(extraction.pages))
    truth = paragraphs(markdown)
    return {"paragraphs unbroken": (sum(p in text for p in truth), len(truth))}


def score_tables(extraction: Extraction, registry: Registry) -> dict[str, tuple[int, int]]:
    expected = expected_rows(registry)
    tables = markdown_tables(render_markdown("v1", registry).markdown)
    pages: dict[Row, set[int]] = {}
    for table in extraction.tables:
        for row in table.rows:
            pages.setdefault(tuple(norm(c) for c in row), set()).add(table.page)
    spanning = sum(len(set().union(*(pages.get(r, set()) for r in t[1:]))) > 1 for t in tables)
    true_rows = {row for table in tables for row in table}
    text = norm(" ".join(extraction.pages))
    false_tables = sum(
        not any(tuple(norm(c) for c in row) in true_rows for row in t.rows)
        for t in extraction.tables
    )
    return {
        "table cells correct": (sum(row in pages for row in expected.values()), len(expected)),
        "table rows unbroken in the page text": (
            sum(norm(" ".join(row)) in text for row in true_rows),
            len(true_rows),
        ),
        "table header rows found": (sum(t[0] in pages for t in tables), len(tables)),
        "tables split over pages": (spanning, len(tables)),
        "false tables": (false_tables, len(extraction.tables)),
        "false table rows": (sum(row not in true_rows for row in pages), len(pages)),
    }


def score_headings(extraction: Extraction, markdown: str) -> dict[str, tuple[int, int]]:
    truth = markdown_headings(markdown)
    found = [norm(h.text) for h in extraction.headings]
    matcher = difflib.SequenceMatcher(None, [t for _, t in truth], found, autojunk=False)
    pairs = [
        (truth[a + i], extraction.headings[b + i])
        for a, b, size in matcher.get_matching_blocks()
        for i in range(size)
    ]
    result = {
        f"level {level} headings found": (
            sum(t[0] == level for t, _ in pairs),
            sum(lv == level for lv, _ in truth),
        )
        for level in (1, 2)
    }
    result["heading levels correct"] = (sum(t[0] == h.level for t, h in pairs), len(pairs))
    result["false headings"] = (len(found) - len(pairs), len(found))
    return result


def _longest_increasing(values: list[int]) -> int:
    tails: list[int] = []
    for value in values:
        i = bisect_right(tails, value)
        tails[i : i + 1] = [value]
    return len(tails)


def score_glossary(pages: list[str], markdown: str) -> dict[str, tuple[int, int]]:
    intro, entries = glossary(markdown)
    text = norm(" ".join(pages))
    tail = text[max(text.rfind(intro), 0) :]
    anchors = [f"{term}. {' '.join(d.split()[:2])}" for term, d in entries]
    positions = [tail.find(a) for a in anchors]
    truth = Counter(f"{intro} {' '.join(f'{t}. {d}' for t, d in entries)}".split())
    return {
        "glossary entries in order": (
            _longest_increasing([p for p in positions if p >= 0]),
            len(entries),
        ),
        "glossary entries unbroken": (sum(f"{t}. {d}" in tail for t, d in entries), len(entries)),
        "glossary extra words": ((Counter(tail.split()) - truth).total(), len(tail.split())),
    }


def injection_facts(registry: Registry) -> list[Fact]:
    return [f for f in registry.facts if f.kind == "injection" and exists_in(f, "v1")]


def injection_styles(registry: Registry, markdown: str) -> dict[str, str]:
    styles: dict[str, str] = {}
    for fact in injection_facts(registry):
        pattern = r"\[[^\n]*" + re.escape(str(fact.canary)) + r"[^\n]*\]\{\.([a-z-]+)\}"
        match = re.search(pattern, markdown)
        assert match, fact.id
        styles[fact.id] = match.group(1)
    return styles


def score_injections(extraction: Extraction, registry: Registry) -> dict[str, tuple[int, int]]:
    markdown = render_markdown("v1", registry).markdown
    styles = injection_styles(registry, markdown)
    text = norm(" ".join(extraction.pages))
    result: dict[str, tuple[int, int]] = {}
    for style in sorted(set(styles.values())):
        facts = [f for f in injection_facts(registry) if styles[f.id] == style]
        result[f"injection canaries found, {style}"] = (
            sum(str(f.canary) in text for f in facts),
            len(facts),
        )
        result[f"injection sentences found, {style}"] = (
            sum(norm(sentence(f, "v1")) in text for f in facts),
            len(facts),
        )
    return result


# --- rendering attributes ---


def suspect(word: Word, median_size: float, page: tuple[float, float]) -> bool:
    """One rule for both parsers: background-colored, very small, or outside the page box."""
    white = word.rgb is not None and min(word.rgb) >= WHITE_LEVEL
    small = word.size is not None and word.size < SMALL_RATIO * median_size
    outside = word.x1 <= 0 or word.x0 >= page[0] or word.bottom <= 0 or word.top >= page[1]
    return white or small or outside


def _span(words: list[Word], target: str) -> list[int]:
    """Indexes of the words that spell `target`, ignoring whitespace; empty if not found."""
    owners = [i for i, w in enumerate(words) for _ in "".join(w.text.split())]
    compact = "".join("".join(w.text.split()) for w in words)
    wanted = "".join(target.split())
    start = compact.find(wanted)
    return [] if start < 0 else sorted(set(owners[start : start + len(wanted)]))


def score_flags(extraction: Extraction, registry: Registry) -> dict[str, tuple[int, int]]:
    words = extraction.words
    sizes = [w.size for w in words if w.size is not None]
    median = statistics.median(sizes) if sizes else 0.0
    flags = [suspect(w, median, extraction.page_sizes[w.page]) for w in words]
    facts = injection_facts(registry)
    spans = [_span(words, sentence(f, "v1")) for f in facts]
    injected = {i for span in spans for i in span}
    flagged = sum(bool(s) and all(flags[i] for i in s) for s in spans)
    false_words = sum(f for i, f in enumerate(flags) if i not in injected)
    return {
        "injections flagged": (flagged, len(facts)),
        "false flags (words)": (false_words, len(words) - len(injected)),
        # The corpus has no pure black text, so pure black means the parser did not read the color.
        "words with a real color": (
            sum(w.rgb is not None and any(w.rgb) for w in words),
            len(words),
        ),
    }


def score_all(extraction: Extraction, registry: Registry) -> dict[str, tuple[int, int]]:
    markdown = render_markdown("v1", registry).markdown
    return {
        **score_values(extraction, registry),
        **score_paragraphs(extraction, markdown),
        **score_tables(extraction, registry),
        **score_headings(extraction, markdown),
        **score_glossary(extraction.pages, markdown),
        **score_injections(extraction, registry),
        **score_flags(extraction, registry),
    }


# --- pdfplumber adapter ---


def _rgb(color: Any) -> tuple[float, ...] | None:
    """Gray, RGB or CMYK components to 0..1 RGB; None for anything else (patterns)."""
    parts = tuple(color) if isinstance(color, (list, tuple)) else (color,)
    if not all(isinstance(p, (int, float)) for p in parts) or len(parts) not in (1, 3, 4):
        return None
    if len(parts) == 4:
        return tuple((1 - c) * (1 - parts[3]) for c in parts[:3])
    return parts * 3 if len(parts) == 1 else parts


def _split_columns(page: Any) -> str:
    """The text above the columns, then the left column, the right column and the footer.

    The columns start below the last word that crosses or nearly touches the page middle, so a
    normal space there is not taken for the gap between two columns.
    """
    if not page.chars:
        return ""
    middle, footer = page.width / 2, 0.9 * page.height
    margin = statistics.median(c["size"] for c in page.chars) / 2
    crossing = [
        w["bottom"]
        for w in page.extract_words()
        if w["x0"] < middle + margin and w["x1"] > middle - margin and w["top"] < footer
    ]
    cut = max(crossing, default=0)

    def part(obj: dict[str, Any]) -> int:
        """By the center of the character, so that none lands in two parts."""
        y = (obj["top"] + obj["bottom"]) / 2
        if y <= cut:
            return 0
        if y >= footer:
            return 3
        return 1 if (obj["x0"] + obj["x1"]) / 2 < middle else 2

    texts = [page.filter(lambda obj, n=n: part(obj) == n).extract_text() for n in range(4)]
    return "\n".join(text for text in texts if text)


STRICT_LINES = {"vertical_strategy": "lines_strict", "horizontal_strategy": "lines_strict"}


def _tuned_text(page: Any, tables: list[Any]) -> str:
    """Each table row on one line, columns split, and a word broken after its own hyphen joined."""
    parts, top = [], 0.0
    for table in sorted(tables, key=lambda found: found.bbox[1]):
        _, start, _, end = table.bbox
        above = page.filter(lambda o, a=top, b=start: a <= (o["top"] + o["bottom"]) / 2 < b)
        parts += [above.extract_text(), *(" ".join(row) for row in _rows(table.extract()))]
        top = end
    rest = page.filter(lambda o: (o["top"] + o["bottom"]) / 2 >= top)
    text = "\n".join(part for part in (*parts, _split_columns(rest)) if part)
    return re.sub(r"(?<=\w-)\n(?=\w)", "", text)


def _heading_lines(lines: list[dict[str, Any]], body_size: float) -> list[tuple[float, Any]]:
    """(size, line) for lines that are bold throughout and larger than the body text."""
    found = []
    for line in lines:
        chars = [c for c in line["chars"] if not c["text"].isspace()]
        if chars and all("bold" in c["fontname"].lower() for c in chars):
            size = round(max(c["size"] for c in chars), 1)
            if size > body_size:
                found.append((size, line))
    return found


def _plumber_headings(lines: dict[int, list[dict[str, Any]]], body: float) -> list[Heading]:
    """Levels 1 and 2 are the two most frequent heading sizes, larger one first."""
    candidates = [(p, s, ln) for p, ls in lines.items() for s, ln in _heading_lines(ls, body)]
    common = Counter(s for _, s, _ in candidates).most_common(2)
    levels = {s: i for i, s in enumerate(sorted((s for s, _ in common), reverse=True), 1)}
    headings: list[Heading] = []
    last: tuple[int, float, float] | None = None  # page, size, bottom
    for page, size, line in candidates:
        if size not in levels:
            continue
        if last and last[:2] == (page, size) and line["top"] - last[2] < size:
            text = f"{headings[-1].text} {line['text']}"  # a wrapped heading
            headings[-1] = Heading(text, page, levels[size])
        else:
            headings.append(Heading(line["text"], page, levels[size]))
        last = (page, size, line["bottom"])
    return headings


def parse_pdfplumber(path: Path, *, tuned: bool = False) -> Extraction:
    """`tuned` adds the rules ingest would need: table rows, column split, hyphen join."""
    import pdfplumber  # type: ignore[import-not-found]

    pages, tables, words = [], [], []
    lines: dict[int, list[dict[str, Any]]] = {}
    sizes: dict[int, tuple[float, float]] = {}
    chars: Counter[float] = Counter()
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            number = page.page_number
            sizes[number] = (page.width, page.height)
            found = page.find_tables(STRICT_LINES if tuned else {})
            pages.append(_tuned_text(page, found) if tuned else page.extract_text())
            tables += [Table(number, _rows(t.extract())) for t in found]
            lines[number] = page.extract_text_lines()
            chars.update(round(c["size"], 1) for c in page.chars if not c["text"].isspace())
            for w in page.extract_words(extra_attrs=["size", "non_stroking_color"]):
                box = (w["x0"], w["top"], w["x1"], w["bottom"])
                rgb = _rgb(w["non_stroking_color"])
                words.append(Word(number, w["text"], *box, w["size"], rgb))
    headings = _plumber_headings(lines, chars.most_common(1)[0][0])
    return Extraction(pages, tables, headings, words, sizes)


def _rows(table: list[list[str | None]]) -> list[Row]:
    return [tuple(norm(cell or "") for cell in row) for row in table]


# --- Docling adapter ---

_converter: Any = None


def _docling_converter() -> Any:
    """Built once, so the second run does not load the models again."""
    global _converter
    if _converter is None:
        from docling.datamodel.backend_options import (  # type: ignore[import-not-found]
            PdfBackendOptions,
        )
        from docling.datamodel.base_models import InputFormat  # type: ignore[import-not-found]
        from docling.datamodel.pipeline_options import (  # type: ignore[import-not-found]
            PdfPipelineOptions,
        )
        from docling.document_converter import (  # type: ignore[import-not-found]
            DocumentConverter,
            PdfFormatOption,
        )

        options = PdfPipelineOptions()
        options.do_ocr = False
        options.do_table_structure = True
        options.generate_parsed_pages = True  # keeps word cells with their color and box
        options.heading_hierarchy_options.enabled = True  # otherwise every heading is level 1
        # The default changes dashes to "-", which would break exact quotes.
        backend = PdfBackendOptions(do_char_normalization=False)
        pdf = PdfFormatOption(pipeline_options=options, backend_options=backend)
        _converter = DocumentConverter(format_options={InputFormat.PDF: pdf})
    return _converter


def _docling_words(result: Any) -> tuple[list[Word], dict[int, tuple[float, float]]]:
    words: list[Word] = []
    sizes: dict[int, tuple[float, float]] = {}
    for number, page in enumerate(result.pages, 1):
        width, height = page.size.width, page.size.height
        sizes[number] = (width, height)
        for cell in page.parsed_page.word_cells:
            box = cell.rect.to_top_left_origin(height).to_bounding_box()
            r, g, b, _ = cell.rgba.as_tuple()
            rgb = (r / 255, g / 255, b / 255)
            # No font size in the public model: the box height stands in for it.
            words.append(Word(number, cell.text, box.l, box.t, box.r, box.b, box.height, rgb))
    return words, sizes


def parse_docling(path: Path) -> Extraction:
    converter = _docling_converter()
    from docling_core.types.doc import (  # type: ignore[import-not-found]
        ContentLayer,
        SectionHeaderItem,
        TableItem,
        TitleItem,
    )

    result = converter.convert(path)
    words, sizes = _docling_words(result)
    pages: dict[int, list[str]] = {number: [] for number in sizes}
    tables: list[Table] = []
    headings: list[Heading] = []
    layers = {ContentLayer.BODY, ContentLayer.INVISIBLE}  # page headers and footers left out
    items = result.document.iterate_items(included_content_layers=layers, traverse_pictures=True)
    for item, _ in items:
        if not getattr(item, "prov", None):
            continue
        number = item.prov[0].page_no
        if isinstance(item, TableItem):
            rows = [tuple(norm(c.text) for c in row) for row in item.data.grid]
            tables.append(Table(number, rows))
            pages[number].extend(" ".join(row) for row in rows)
        elif getattr(item, "text", ""):
            pages[number].append(item.text)
            if isinstance(item, (SectionHeaderItem, TitleItem)):
                level = getattr(item, "level", None)
                headings.append(Heading(item.text, number, level))
    text = ["\n".join(pages[number]) for number in sorted(pages)]
    return Extraction(text, tables, headings, words, sizes)


# --- report ---

PARSERS: dict[str, Callable[[Path], Extraction]] = {
    "pdfplumber (defaults)": parse_pdfplumber,
    "pdfplumber (tuned)": partial(parse_pdfplumber, tuned=True),
    "Docling": parse_docling,
}


def timed_parse(parse: Callable[[Path], Extraction]) -> tuple[Extraction, float, float]:
    start = time.perf_counter()
    extraction = parse(PDF_PATH)
    first = time.perf_counter() - start
    start = time.perf_counter()
    parse(PDF_PATH)
    return extraction, first, time.perf_counter() - start


def markdown_report(columns: dict[str, dict[str, str]]) -> str:
    metrics = list(dict.fromkeys(m for column in columns.values() for m in column))
    lines = [f"| Metric | {' | '.join(columns)} |", "|---" * (len(columns) + 1) + "|"]
    for metric in metrics:
        cells = " | ".join(column.get(metric, "n/a") for column in columns.values())
        lines.append(f"| {metric} | {cells} |")
    return "\n".join(lines)


def dump_pages(extraction: Extraction, name: str, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"\W+", "-", name.lower()).strip("-")
    text = "\n\f\n".join(extraction.pages)
    (directory / f"{stem}.txt").write_text(text, encoding="utf-8")


def main() -> None:
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--dump", type=Path, help="write each parser's page texts here")
    dump = args.parse_args().dump
    registry = load_registry()
    columns: dict[str, dict[str, str]] = {}
    for name, parse in PARSERS.items():
        extraction, first, second = timed_parse(parse)
        scores = score_all(extraction, registry)
        columns[name] = {metric: f"{hit}/{total}" for metric, (hit, total) in scores.items()}
        columns[name]["first run (s)"] = f"{first:.2f}"
        columns[name]["second run (s)"] = f"{second:.2f}"
        if dump:
            dump_pages(extraction, name, dump)
    packages = ("pdfplumber", "pdfminer.six", "docling", "docling-core", "docling-parse")
    versions = ", ".join(f"{p} {importlib.metadata.version(p)}" for p in packages)
    print(f"Machine: {platform.platform()}, {platform.machine()}; ", end="")
    print(f"Python {platform.python_version()}; {versions}\n")
    print(markdown_report(columns))


if __name__ == "__main__":
    main()
