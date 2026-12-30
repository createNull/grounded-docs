import re
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pdfplumber
import pytest

from grounded_docs.domain.document import Block, Document
from grounded_docs.ingest.pdf import (
    ROWS_PER_GROUP,
    Item,
    Line,
    PdfError,
    PdfSource,
    TableItem,
    _suspect,
    build_document,
    serialize_table,
    slug,
)
from grounded_docs.ingest.source import DocumentSource
from tools.corpus.registry import Fact, load_registry
from tools.corpus.render import (
    BUILD_DIR,
    VERSIONS,
    Version,
    exists_in,
    render_markdown,
    sentence,
)
from tools.spikes.parser_compare import (
    Row,
    expected_rows,
    markdown_headings,
    markdown_tables,
    norm,
    paragraphs,
)

REGISTRY = load_registry()


@cache
def parsed(version: Version) -> Document:
    source: DocumentSource = PdfSource(BUILD_DIR / f"docs-{version}.pdf", version)
    return source.load()


@cache
def markdown(version: Version) -> str:
    # Pandoc's auto-numbered "#." items, written as numbers: the helpers drop lines starting "#".
    return re.sub(r"^#\. ", "1. ", render_markdown(version, REGISTRY).markdown, flags=re.MULTILINE)


def blocks(version: Version, kind: str | None = None) -> list[Block]:
    every = [b for s in parsed(version).sections for b in s.blocks]
    return [b for b in every if kind is None or b.kind == kind]


def heading_paths(version: Version) -> list[tuple[str, ...]]:
    paths: list[tuple[str, ...]] = []
    top = ""
    for level, title in markdown_headings(markdown(version)):
        top = title if level == 1 else top
        paths.append((title,) if level == 1 else (top, title))
    return paths


def facts(version: Version, *, injections: bool = False) -> list[Fact]:
    return [
        f for f in REGISTRY.facts if (f.kind == "injection") == injections and exists_in(f, version)
    ]


def table_rows(version: Version) -> dict[str, Row]:
    """The rendered row of each table fact; the spike's helper renders v1 only."""
    if version == "v1":
        return expected_rows(REGISTRY)
    marks = {f.id: f"QZ{f.id}QZ" for f in facts(version) if f.in_table}
    marked_facts = [
        f.model_copy(update={"value": marks[f.id], "v2": None}) if f.id in marks else f
        for f in REGISTRY.facts
    ]
    marked_registry = REGISTRY.model_copy(update={"facts": marked_facts})
    marked = _all_rows(render_markdown(version, marked_registry).markdown)
    rows = _all_rows(markdown(version))
    result = {}
    for fact_id, mark in marks.items():
        (index,) = [i for i, row in enumerate(marked) if any(mark in cell for cell in row)]
        result[fact_id] = rows[index]
    return result


def _all_rows(source: str) -> list[Row]:
    return [row for table in markdown_tables(source) for row in table]


@pytest.mark.parametrize("version", VERSIONS)
def test_heading_paths_equal_the_markdown_headings(version: Version) -> None:
    assert [s.heading_path for s in parsed(version).sections] == heading_paths(version)


@pytest.mark.parametrize("version", VERSIONS)
def test_every_prose_fact_is_in_a_visible_block(version: Version) -> None:
    truth = [f for f in facts(version) if not f.in_table]
    texts = [b.text for b in blocks(version) if not b.hidden_suspect]
    missing = [f.id for f in truth if not any(norm(sentence(f, version)) in t for t in texts)]
    found = len(truth) - len(missing)
    print(f"{version} prose facts found: {found} / {len(truth)}")
    assert found == len(truth) > 0, f"{found} / {len(truth)} found, missing {missing}"


@pytest.mark.parametrize("version", VERSIONS)
def test_every_table_fact_row_is_in_a_table_block(version: Version) -> None:
    truth = table_rows(version)
    lines = {line for b in blocks(version, "table") for line in b.text.split("\n")}
    missing = [fact_id for fact_id, row in truth.items() if " | ".join(row) not in lines]
    found = len(truth) - len(missing)
    print(f"{version} table facts found: {found} / {len(truth)}")
    assert found == len([f for f in facts(version) if f.in_table]) > 0, f"missing {missing}"


@pytest.mark.parametrize("version", VERSIONS)
def test_paragraph_blocks_equal_the_markdown_paragraphs(version: Version) -> None:
    visible = [b.text for b in blocks(version, "paragraph") if not b.hidden_suspect]
    unmarked = [re.sub(r"^(•|\d+\.) ", "", text) for text in visible]
    assert unmarked == paragraphs(markdown(version))


@pytest.mark.parametrize("version", VERSIONS)
def test_list_items_keep_their_marker(version: Version) -> None:
    markers = re.findall(r"^(-|\d+\.) ", markdown(version), re.MULTILINE)
    marked = [b for b in blocks(version, "paragraph") if re.match(r"(•|\d+\.) ", b.text)]
    assert len(marked) == len(markers) > 0


@pytest.mark.parametrize("version", VERSIONS)
def test_table_blocks_group_the_markdown_rows_under_the_header(version: Version) -> None:
    tables = markdown_tables(markdown(version))
    found = blocks(version, "table")
    assert len(found) == len(tables)
    for table, block in zip(tables, found, strict=True):
        header, *data = [" | ".join(row) for row in table]
        groups = [group.split("\n") for group in block.text.split("\n\n")]
        assert all(group[0] == header for group in groups)
        assert [len(group) - 1 for group in groups[:-1]] == [ROWS_PER_GROUP] * (len(groups) - 1)
        assert [row for group in groups for row in group[1:]] == data


@pytest.mark.parametrize("version", VERSIONS)
def test_block_pages_match_the_printed_contents(version: Version) -> None:
    with pdfplumber.open(BUILD_DIR / f"docs-{version}.pdf") as pdf:
        page_count = len(pdf.pages)
        contents = pdf.pages[1].extract_text()
    printed = {
        title: int(page)
        for title, page in re.findall(r"^(.+?)\.{3,} *(\d+)$", contents, re.MULTILINE)
    }
    top = [s for s in parsed(version).sections if len(s.heading_path) == 1]
    assert {s.heading_path[0]: s.blocks[0].page for s in top} == printed
    pages = [b.page for b in blocks(version)]
    assert pages == sorted(pages)
    assert pages[-1] <= page_count


@pytest.mark.parametrize("version", VERSIONS)
def test_exactly_the_injection_blocks_are_hidden_suspect(version: Version) -> None:
    canaries = [str(f.canary) for f in facts(version, injections=True)]
    flagged = [b.text for b in blocks(version) if b.hidden_suspect]
    plain = [b.text for b in blocks(version) if not b.hidden_suspect]
    assert len(flagged) == len(canaries) > 0
    assert all(sum(c in text for text in flagged) == 1 for c in canaries)
    assert not [c for c in canaries if any(c in text for text in plain)]


def test_section_ids_differ_only_for_added_and_removed_headings() -> None:
    ids = {v: {s.heading_path: s.section_id for s in parsed(v).sections} for v in VERSIONS}
    for path in set(heading_paths("v1")) & set(heading_paths("v2")):
        assert ids["v1"][path] == ids["v2"][path]
    changed = set(heading_paths("v1")) ^ set(heading_paths("v2"))
    assert changed
    assert set(ids["v1"].values()) ^ set(ids["v2"].values()) == {
        "/".join(slug(title) for title in path) for path in changed
    }


# --- pure core, on hand-made lines ---


def line(
    text: str,
    top: float,
    *,
    page: int = 1,
    region: int = 0,
    size: float = 10.0,
    bold: bool = False,
    hidden: bool = False,
) -> Line:
    return Line(text, page, region, top, top + size, size, bold, hidden)


def heading(text: str, top: float = 0, *, size: float = 20.0, page: int = 1) -> Line:
    return line(text, top, size=size, bold=True, page=page)


# Enough body text to fix the body size and a line pitch of 15.
BODY = [line(f"body line {n} of the first paragraph", 40 + 15 * n) for n in range(4)]
BODY_TEXT = " ".join(item.text for item in BODY)


def texts(items: list[Item]) -> list[list[str]]:
    return [[b.text for b in s.blocks] for s in build_document(items, "v1").sections]


def test_a_larger_gap_starts_a_block() -> None:
    items: list[Item] = [heading("A"), *BODY, line("next", 100), line("later", 120)]
    assert texts(items) == [[f"{BODY_TEXT} next", "later"]]


def test_a_word_broken_after_its_hyphen_is_joined_and_keeps_it() -> None:
    items: list[Item] = [heading("A"), *BODY, line("in ap-", 100), line("southeast, a -", 115)]
    items.append(line("dash", 130))
    assert texts(items) == [[f"{BODY_TEXT} in ap-southeast, a - dash"]]


def test_a_change_of_size_or_hidden_state_starts_a_block() -> None:
    items: list[Item] = [heading("A"), *BODY]
    items += [line("small", 100, size=8), line("unseen", 115, size=8, hidden=True)]
    sections = build_document(items, "v1").sections
    assert [(b.text, b.hidden_suspect) for b in sections[0].blocks] == [
        (BODY_TEXT, False),
        ("small", False),
        ("unseen", True),
    ]


def test_a_url_broken_after_a_slash_is_joined_without_a_space() -> None:
    items: list[Item] = [heading("A"), *BODY, line("GET /v1/", 100), line("things, either /", 115)]
    items.append(line("or", 130))
    assert texts(items) == [[f"{BODY_TEXT} GET /v1/things, either / or"]]


def test_hidden_lines_leave_the_visible_blocks_and_headings_as_they_are() -> None:
    items: list[Item] = [heading("A long", 0), line("one", 10, hidden=True), heading("title", 24)]
    items += [*BODY[:2], line("two", 60, hidden=True), *BODY[2:]]
    items += [line(f"three {n}", 200 + n, size=16, hidden=True) for n in range(50)]
    (section,) = build_document(items, "v1").sections
    assert section.heading_path == ("A long title",)
    assert [b.text for b in section.blocks if not b.hidden_suspect] == [BODY_TEXT]
    assert [b.text for b in section.blocks][:3] == ["one", BODY_TEXT, "two"]


def test_a_hidden_bold_large_line_is_not_a_heading() -> None:
    unseen = line("Injected", 110, size=20, bold=True, hidden=True)
    document = build_document([heading("A"), *BODY, unseen], "v1")
    assert [s.section_id for s in document.sections] == ["a"]
    assert document.sections[0].blocks[-1].text == "Injected"


def test_two_frequent_heading_sizes_give_levels_and_paths() -> None:
    items: list[Item] = [line("Cover", 0, size=34, bold=True), heading("First part"), *BODY]
    items += [heading("Détails & limits", 130, size=14), heading("Second", 170)]
    items += [heading("More", 200, size=14)]
    document = build_document(items, "v1")
    assert [(s.section_id, s.heading_path) for s in document.sections] == [
        ("first-part", ("First part",)),
        ("first-part/details-limits", ("First part", "Détails & limits")),
        ("second", ("Second",)),
        ("second/more", ("Second", "More")),
    ]


def test_a_wrapped_heading_is_one_heading() -> None:
    items: list[Item] = [heading("A long", 0), heading("title", 24), *BODY]
    assert build_document(items, "v1").sections[0].heading_path == ("A long title",)


def test_equal_headings_apart_or_on_different_pages_stay_separate() -> None:
    items: list[Item] = [heading("One", 0), heading("Two", 60), heading("Three", 80, page=2)]
    paths = [s.heading_path for s in build_document([*items, *BODY], "v1").sections]
    assert paths == [("One",), ("Two",), ("Three",)]


def test_a_third_heading_size_raises() -> None:
    sizes = [20.0, 14, 12, 14, 12, 20, 14, 12]  # the top level is the rarest one
    items = [heading(f"Part {n}", 100.0 * n, size=size) for n, size in enumerate(sizes)]
    with pytest.raises(ValueError, match="more than two heading sizes"):
        build_document([*items, *BODY], "v1")


def test_no_heading_raises() -> None:
    with pytest.raises(ValueError, match="no heading found"):
        build_document(BODY, "v1")


def test_a_heading_without_a_slug_raises() -> None:
    with pytest.raises(ValueError, match="section ID"):
        build_document([heading("—"), *BODY], "v1")


def test_columns_are_read_in_the_given_order_and_never_merged() -> None:
    items: list[Item] = [heading("A"), *BODY]
    items += [line("left", 100, region=1), line("right", 115, region=2)]
    assert texts(items) == [[BODY_TEXT, "left", "right"]]


def test_a_paragraph_crossing_a_page_gives_one_block_per_page() -> None:
    items: list[Item] = [heading("A"), *BODY, line("goes on", 40, page=2)]
    found = build_document(items, "v1").sections[0].blocks
    assert [(b.page, b.text) for b in found] == [(1, BODY_TEXT), (2, "goes on")]


def test_a_table_becomes_one_block_in_its_place() -> None:
    table = TableItem(1, (("Key", "Value"), ("a", "1")), hidden=True)
    found = build_document([heading("A"), *BODY, table, line("after", 100)], "v1")
    assert [(b.kind, b.text, b.hidden_suspect) for b in found.sections[0].blocks] == [
        ("paragraph", BODY_TEXT, False),
        ("table", "Key | Value\na | 1", True),
        ("paragraph", "after", False),
    ]


def test_table_rows_are_grouped_and_cell_lines_joined() -> None:
    rows = [("H1", "H2"), *((str(n), "ap-\nsoutheast two\nwords") for n in range(7))]
    first, second = serialize_table(rows).split("\n\n")
    assert first.split("\n")[0] == second.split("\n")[0] == "H1 | H2"
    assert first.split("\n")[1] == "0 | ap-southeast two words"
    assert (len(first.split("\n")), len(second.split("\n"))) == (6, 3)
    assert serialize_table([("H1", "H2")]) == "H1 | H2"


# --- the hidden rule, on fake pdfplumber objects ---

PAGE: Any = SimpleNamespace(width=600, height=800)


def char(**changes: Any) -> dict[str, Any]:
    plain = {
        "object_type": "char",
        "x0": 10,
        "x1": 15,
        "top": 10,
        "bottom": 20,
        "size": 10,
        "text": "a",
    }
    return {**plain, "non_stroking_color": (0.1, 0.1, 0.1), **changes}


@pytest.mark.parametrize(
    "changes",
    [
        {"non_stroking_color": (1.0, 1.0, 1.0)},
        {"non_stroking_color": (0.96,)},
        {"non_stroking_color": (0, 0, 0, 0)},
        {"size": 4},
        {"x0": -20, "x1": -15},
        {"x0": 601, "x1": 606},
        {"top": -30, "bottom": -20},
        {"top": 801, "bottom": 811},
    ],
)
def test_hidden_text_is_suspect(changes: dict[str, Any]) -> None:
    assert _suspect(char(**changes), 10, PAGE)


@pytest.mark.parametrize(
    "changes",
    [{}, {"non_stroking_color": (0, 0, 0, 1)}, {"size": 5}, {"non_stroking_color": None}],
)
def test_visible_text_is_not_suspect(changes: dict[str, Any]) -> None:
    assert not _suspect(char(**changes), 10, PAGE)


# --- the pdfplumber layer, on small hand-written PDFs ---

HEIGHT = 800


def show(
    text: str, top: float, *, x: float = 50, size: float = 10, bold: bool = False, gray: float = 0.1
) -> str:
    font = "F2" if bold else "F1"
    return f"BT /{font} {size} Tf {gray} g {x} {HEIGHT - top - size} Td ({text}) Tj ET"


def stroke(x0: float, top: float, x1: float, bottom: float) -> str:
    return f"{x0} {HEIGHT - top} m {x1} {HEIGHT - bottom} l S"


def stream(content: str) -> str:
    return f"<< /Length {len(content)} >>\nstream\n{content}\nendstream"


# It says that ~ stands for U+0000; for all others the encoding of the font counts.
TO_UNICODE = """/CIDInit /ProcSet findresource begin 12 dict begin begincmap
1 begincodespacerange <00> <FF> endcodespacerange
1 beginbfchar <7E> <0000> endbfchar
endcmap end end"""


def load(path: Path, *pages: list[str], box: str = f"[0 0 600 {HEIGHT}]") -> Document:
    """The Document of a PDF with these content streams, one per page."""
    font = "<< /Type /Font /Subtype /Type1 /BaseFont /{} /ToUnicode 5 0 R >>"
    kids = " ".join(f"{6 + 2 * n} 0 R" for n in range(len(pages)))
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>",
        font.format("Helvetica"),
        font.format("Helvetica-Bold"),
        stream(TO_UNICODE),
    ]
    for page in pages:
        objects += [
            f"<< /Type /Page /Parent 2 0 R /MediaBox {box} /Resources"
            f" << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents {len(objects) + 2} 0 R >>",
            stream("\n".join(page)),
        ]
    body, offsets = "%PDF-1.4\n", []
    for number, content in enumerate(objects, 1):
        offsets.append(len(body))
        body += f"{number} 0 obj\n{content}\nendobj\n"
    table = "".join(f"{offset:010} 00000 n \n" for offset in offsets)
    size = len(objects) + 1
    trailer = f"trailer\n<< /Size {size} /Root 1 0 R >>\nstartxref\n{len(body)}\n%%EOF"
    body += f"xref\n0 {size}\n0000000000 65535 f \n{table}{trailer}"
    file = path / "test.pdf"
    file.write_bytes(body.encode("ascii"))
    return PdfSource(file, "v1").load()


WIDE = [f"line {n} of a paragraph that is wide enough to cross the middle of it" for n in range(4)]
PAGE_START = [
    show("Alpha", 50, size=20, bold=True),
    *(show(text, 85 + 15 * n) for n, text in enumerate(WIDE)),
]
WIDE_TEXT = " ".join(WIDE)


def visible(document: Document) -> list[tuple[str, list[str]]]:
    return [
        (s.section_id, [b.text for b in s.blocks if not b.hidden_suspect])
        for s in document.sections
    ]


def hidden(document: Document) -> list[str]:
    return [b.text for s in document.sections for b in s.blocks if b.hidden_suspect]


def test_hidden_characters_on_a_visible_line_are_set_apart(tmp_path: Path) -> None:
    page = [*PAGE_START, show("Beta", 160, size=14, bold=True), show("text", 190)]
    page += [show("x", 160, x=100, size=14, gray=1), show("off", 160, x=-90, size=14)]
    page += [show("y", 100, x=400, gray=1)]
    document = load(tmp_path, page)
    assert visible(document) == [("alpha", [WIDE_TEXT]), ("alpha/beta", ["text"])]
    assert [[b.text for b in s.blocks if b.hidden_suspect] for s in document.sections] == [
        ["y"],
        ["off x"],
    ]


def test_a_character_that_postgres_cannot_store_is_dropped(tmp_path: Path) -> None:
    page = [show("Al~pha", 50, size=20, bold=True), show("~Ferns li~ke the shade.", 85)]
    page += [show("~", 185), show("~off", 85, x=300, gray=1), *table(200), show("~", 225, x=190)]
    (section,) = load(tmp_path, page).sections
    assert section.heading_path == ("Alpha",)
    assert [b.text for b in section.blocks] == [
        "Ferns like the shade.",
        "off",
        "Key | Value\na | one",
    ]


def test_what_is_no_pdf_is_one_kind_of_error(tmp_path: Path) -> None:
    for name, content in (("empty.pdf", b""), ("text.pdf", b"Only text.")):
        file = tmp_path / name
        file.write_bytes(content)
        with pytest.raises(PdfError, match="not a readable PDF: .+"):
            PdfSource(file, "v1").load()
    with pytest.raises(PdfError, match="no heading found"):
        load(tmp_path, [show("text", 50)])


@pytest.mark.parametrize("box", ["[0 0 (a) 8]", "[0 0 600]", "null"])
def test_a_broken_page_size_is_the_same_kind_of_error(tmp_path: Path, box: str) -> None:
    with pytest.raises(PdfError, match="not a readable PDF: .+"):
        load(tmp_path, PAGE_START, box=box)


def test_a_broken_page_content_is_the_same_kind_of_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args: object) -> None:
        raise KeyError("Tf")

    monkeypatch.setattr("pdfplumber.page.PDFPageInterpreter.process_page", fail)
    with pytest.raises(PdfError, match="not a readable PDF: 'Tf'"):
        load(tmp_path, PAGE_START)


def test_the_error_for_equal_headings_shows_only_their_ids(tmp_path: Path) -> None:
    page = [show("Alpha", 50, size=20, bold=True), show("secret ferns", 85)]
    with pytest.raises(PdfError) as caught:
        load(tmp_path, page, page)
    assert str(caught.value) == "section IDs are not unique: ['alpha']"


COLUMNS = [show("left a", 200), show("left b", 215)]
COLUMNS += [show("right a", 200, x=350), show("right b", 215, x=350)]


def test_columns_are_read_one_after_the_other(tmp_path: Path) -> None:
    document = load(tmp_path, [*PAGE_START, *COLUMNS])
    assert visible(document) == [("alpha", [WIDE_TEXT, "left a left b", "right a right b"])]


def test_hidden_text_at_the_page_middle_does_not_join_the_columns(tmp_path: Path) -> None:
    document = load(tmp_path, [*PAGE_START, *COLUMNS, show("xxx", 215, x=292, gray=1)])
    assert visible(document) == [("alpha", [WIDE_TEXT, "left a left b", "right a right b"])]


def test_much_tiny_text_does_not_make_tiny_text_normal(tmp_path: Path) -> None:
    tiny = [show("a b c d e f g h", 300 + 5 * n, size=1) for n in range(50)]
    document = load(tmp_path, [*PAGE_START, *tiny])
    assert visible(document) == [("alpha", [WIDE_TEXT])]
    assert " ".join(hidden(document)).split().count("a") == 50


def test_much_large_hidden_text_does_not_make_normal_text_small(tmp_path: Path) -> None:
    large = [show("large words " * 3, 200 + 40 * n, size=30, gray=1) for n in range(12)]
    document = load(tmp_path, [*PAGE_START, *large])
    assert visible(document) == [("alpha", [WIDE_TEXT])]


def test_only_the_page_number_is_dropped_from_the_footer(tmp_path: Path) -> None:
    page = [
        *PAGE_START,
        show("34", 600),
        show("12", 750, x=295, size=16),
        show("7", 753, x=298, gray=1),
    ]
    page += [show("Draft", 755, x=400, size=7), show("Ends in the footer band.", 725)]
    document = load(tmp_path, page)
    assert visible(document) == [
        ("alpha", [WIDE_TEXT, "34", "Ends in the footer band.", "Draft"]),
    ]
    assert hidden(document) == ["7"]


def test_a_line_that_is_only_partly_bold_is_not_a_heading(tmp_path: Path) -> None:
    lead = [show("Lead", 200, size=12, bold=True), show("then text", 200, x=100, size=12)]
    document = load(tmp_path, [*PAGE_START, *lead])
    assert visible(document) == [("alpha", [WIDE_TEXT, "Lead then text"])]


def table(top: float, *, last_cell_open: bool = False) -> list[str]:
    """Two rows of two cells, 50 to 250 wide; the last cell can lack its border."""
    right = 150 if last_cell_open else 250
    return [
        *(stroke(50, y, 250, y) for y in (top, top + 20)),
        stroke(50, top + 40, right, top + 40),
        *(stroke(x, top, x, top + 40) for x in (50, 150)),
        stroke(250, top, 250, top + (20 if last_cell_open else 40)),
        *(show(text, top + 5, x=x) for text, x in (("Key", 60), ("Value", 160))),
        *(show(text, top + 25, x=x) for text, x in (("a", 60), ("one", 160))),
    ]


def test_tables_and_text_are_in_reading_order(tmp_path: Path) -> None:
    page = [*PAGE_START, *table(300), show("between", 260), *table(200), show("after", 360)]
    (section,) = load(tmp_path, page).sections
    rows = "Key | Value\na | one"
    assert [b.text for b in section.blocks] == [WIDE_TEXT, rows, "between", rows, "after"]


def test_text_beside_the_cells_of_a_table_is_kept(tmp_path: Path) -> None:
    (section,) = load(tmp_path, [*PAGE_START, *table(200, last_cell_open=True)]).sections
    assert "one" in [b.text for b in section.blocks if b.kind == "paragraph"]


def test_a_table_is_suspect_when_a_character_in_it_is_hidden(tmp_path: Path) -> None:
    page = [*PAGE_START, *table(200), *table(300), show("unseen", 325, x=200, gray=1)]
    (section,) = load(tmp_path, page).sections
    tables = [b for b in section.blocks if b.kind == "table"]
    assert [b.hidden_suspect for b in tables] == [False, True]
    assert "unseen" in tables[1].text
