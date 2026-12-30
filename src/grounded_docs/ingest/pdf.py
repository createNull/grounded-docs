"""PDF to `Document` with pdfplumber and the rules of ADR-0001.

The pdfplumber layer (`read_items`) turns pages into lines and tables in reading order; everything
after it is pure. What comes before the first heading (the cover and the contents page) is dropped.
Document text is untrusted: it is only copied, never logged or interpreted. Hidden text gets lines
and blocks of its own, so that it cannot change the visible ones.
"""

import math
import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import pdfplumber
from pdfplumber.page import Page
from pdfplumber.table import Table
from pdfplumber.utils.exceptions import PdfminerException
from pydantic import ValidationError

from grounded_docs.domain.document import Block, Document, Section

ROWS_PER_GROUP = 5
FOOTER_START = 0.9  # share of the page height where the footer band begins
WHITE_LEVEL = 0.95  # every color channel at or above this counts as the page background
SMALL_RATIO = 0.5  # smaller than this share of the median size counts as hidden
SMALL_SIZE = 3.0  # as does anything below this, in points, whatever the median is
PITCH_SLACK = 1.2  # a distance above this many line pitches starts a new block
STRICT_LINES = {"vertical_strategy": "lines_strict", "horizontal_strategy": "lines_strict"}

BBox = tuple[float, float, float, float]  # x0, top, x1, bottom


@dataclass(frozen=True)
class Line:
    text: str
    page: int
    region: int  # lines of different regions (columns) of one page never share a block
    top: float
    bottom: float
    size: float
    bold: bool  # throughout
    hidden: bool


@dataclass(frozen=True)
class TableItem:
    page: int
    rows: tuple[tuple[str, ...], ...]  # header first; a cell may hold line breaks
    hidden: bool  # any of it


Item = Line | TableItem


@dataclass(frozen=True)
class _Heading:
    level: int
    lines: list[Line]

    @property
    def title(self) -> str:
        return join_lines([line.text for line in self.lines])


class PdfError(ValueError):
    """The file is no readable PDF, or no document can be made from it."""


class PdfSource:
    def __init__(self, path: Path, version: str) -> None:
        self._path = path
        self._version = version

    def load(self) -> Document:
        """Raises `PdfError`."""
        try:
            return build_document(read_items(self._path), self._version)
        except PdfminerException as error:  # of the content of a page, which is read late
            raise PdfError(f"not a readable PDF: {error}") from error
        except ValidationError as error:  # its own text would show a part of the document
            said = (e["msg"].removeprefix("Value error, ") for e in error.errors())
            raise PdfError("; ".join(said)) from None
        except ValueError as error:
            raise PdfError(str(error)) from error


# --- pure core ---


def build_document(items: Sequence[Item], version: str) -> Document:
    """Sections from lines and tables given in reading order.

    Raises ValueError when there is no heading, when there are more heading sizes than levels, or
    when a heading has no usable slug.
    """
    lines = [i for i in items if isinstance(i, Line) and not i.hidden]
    body_size = _body_size(lines)
    parts = _find_headings(items, body_size)
    threshold = PITCH_SLACK * _line_pitch(lines, body_size)
    sections: list[Section] = []
    path: tuple[tuple[int, str], ...] = ()
    content: list[Item] = []
    for part in (*parts, None):
        if part is not None and not isinstance(part, _Heading):
            content.append(part)
            continue
        if path:
            sections.append(_section(tuple(title for _, title in path), content, threshold))
        content = []
        if part is not None:
            parents = tuple(p for p in path if p[0] < part.level)
            path = (*parents, (part.level, part.title))
    if not sections:
        raise ValueError("no heading found: headings are bold lines larger than the body text")
    return Document(version=version, sections=tuple(sections))


def slug(title: str) -> str:
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    result = re.sub(r"[^a-z0-9]+", "-", ascii_title.lower()).strip("-")
    if not result:
        raise ValueError("a heading has no ASCII letter or digit to build its section ID from")
    return result


def join_lines(lines: Sequence[str]) -> str:
    """With one space, except after a word's own hyphen or a slash (in a URL) at the line end."""
    text = lines[0]
    for line in lines[1:]:
        broken_word = re.search(r"\w-$|\S/$", text) and re.match(r"\w", line)
        text += line if broken_word else f" {line}"
    return text


def serialize_table(rows: Sequence[Sequence[str]]) -> str:
    """Data rows in groups, each group under its own copy of the header row."""
    header, *data = [
        " | ".join(join_lines([" ".join(part.split()) for part in c.split("\n")]) for c in row)
        for row in rows
    ]
    starts = range(0, max(len(data), 1), ROWS_PER_GROUP)
    return "\n\n".join("\n".join([header, *data[i : i + ROWS_PER_GROUP]]) for i in starts)


def _body_size(lines: Sequence[Line]) -> float:
    """The size of most characters."""
    sizes: Counter[float] = Counter()
    for line in lines:
        sizes[line.size] += len(line.text)
    return sizes.most_common(1)[0][0] if sizes else 0.0


def _line_pitch(lines: Sequence[Line], body_size: float) -> float:
    """The most common distance between the tops of two neighboring lines of body text."""
    distances = Counter(
        round(line.top - previous.top, 1)
        for previous, line in pairwise(lines)
        if (previous.page, previous.region) == (line.page, line.region)
        and previous.size == line.size == body_size
    )
    return distances.most_common(1)[0][0] if distances else math.inf


def _is_heading_line(item: Item, body_size: float) -> bool:
    # A hidden line must not create a section.
    return isinstance(item, Line) and item.bold and not item.hidden and item.size > body_size


def _find_headings(items: Sequence[Item], body_size: float) -> list[Item | _Heading]:
    """Replaces heading lines by headings; a wrapped heading becomes one."""
    sizes = Counter(i.size for i in items if isinstance(i, Line) and _is_heading_line(i, body_size))
    ordered = sorted((size for size, _ in sizes.most_common(2)), reverse=True)
    levels = {size: level for level, size in enumerate(ordered, 1)}
    result: list[Item | _Heading] = []
    found = False
    current: _Heading | None = None  # the heading that the next visible line may continue
    for item in items:
        if not isinstance(item, Line) or not _is_heading_line(item, body_size):
            result.append(item)
            if not (isinstance(item, Line) and item.hidden):
                current = None
        elif item.size not in levels:
            if found:  # as plain text it would file what follows under the wrong section
                raise ValueError("more than two heading sizes")
            result.append(item)
        elif current and _continues(current.lines[-1], item):
            current.lines.append(item)
        else:
            current = _Heading(levels[item.size], [item])
            result.append(current)
            found = True
    return result


def _continues(previous: Line, line: Line) -> bool:
    same_place = (previous.page, previous.region) == (line.page, line.region)
    return same_place and previous.size == line.size and line.top - previous.bottom < line.size


def _starts_block(previous: Line, line: Line, threshold: float) -> bool:
    return (
        (previous.page, previous.region) != (line.page, line.region)
        or previous.size != line.size
        or line.top - previous.top > threshold
    )


def _blocks(content: Sequence[Item], threshold: float) -> tuple[Block, ...]:
    """Visible and hidden lines are grouped apart; blocks are in the order of their first line."""
    groups: list[TableItem | list[Line]] = []
    current: dict[bool, list[Line]] = {}  # the open paragraph per hidden state
    for item in content:
        if isinstance(item, TableItem):
            groups.append(item)
            current = {}
        elif item.hidden in current and not _starts_block(
            current[item.hidden][-1], item, threshold
        ):
            current[item.hidden].append(item)
        else:
            current[item.hidden] = [item]
            groups.append(current[item.hidden])
    return tuple(_block(group) for group in groups)


def _block(group: TableItem | list[Line]) -> Block:
    if isinstance(group, TableItem):
        text = serialize_table(group.rows)
        return Block(kind="table", text=text, page=group.page, hidden_suspect=group.hidden)
    text = join_lines([line.text for line in group])
    return Block(kind="paragraph", text=text, page=group[0].page, hidden_suspect=group[0].hidden)


def _section(path: tuple[str, ...], content: Sequence[Item], threshold: float) -> Section:
    section_id = "/".join(slug(title) for title in path)
    return Section(section_id=section_id, heading_path=path, blocks=_blocks(content, threshold))


# --- pdfplumber layer ---


@contextmanager
def _open_pages(path: Path) -> Iterator[list[Page]]:
    try:
        pdf = pdfplumber.open(path)
        pages = pdf.pages
    except Exception as error:  # a broken page tree or page size raises errors of many kinds
        raise PdfError(f"not a readable PDF: {error}") from error
    with pdf:
        yield pages


def read_items(path: Path) -> list[Item]:
    """Lines and tables of all pages, in reading order."""
    with _open_pages(path) as all_pages:
        # Postgres cannot store U+0000, which a broken font table gives for a glyph.
        pages = [page.filter(lambda obj: obj.get("text") != "\0") for page in all_pages]
        # Only what is visible at any median, or much hidden text could shift it.
        sizes = [
            c["size"]
            for page in pages
            for c in page.chars
            if not c["text"].isspace() and not _suspect(c, 0.0, page)
        ]
        median = statistics.median(sizes) if sizes else 0.0
        return [item for page in pages for item in _page_items(page, median)]


def _mid_x(obj: dict[str, Any]) -> float:
    return float(obj["x0"] + obj["x1"]) / 2


def _mid_y(obj: dict[str, Any]) -> float:
    return float(obj["top"] + obj["bottom"]) / 2


def _inside(obj: dict[str, Any], box: BBox) -> bool:
    """By the center of the object, so that no character lands in two places."""
    return box[0] <= _mid_x(obj) < box[2] and box[1] <= _mid_y(obj) < box[3]


def _suspect(char: dict[str, Any], median_size: float, page: Page) -> bool:
    """Near-white, very small, or outside the page; False for anything but a character."""
    if char["object_type"] != "char":
        return False
    color = char["non_stroking_color"]
    parts = tuple(color) if isinstance(color, (list, tuple)) else (color,)
    white = False
    if all(isinstance(p, (int, float)) for p in parts):
        if len(parts) == 4:  # CMYK: white is no ink at all
            white = all((1 - p) * (1 - parts[3]) >= WHITE_LEVEL for p in parts[:3])
        elif len(parts) in (1, 3):
            white = min(parts) >= WHITE_LEVEL
    small = char["size"] < max(SMALL_SIZE, SMALL_RATIO * median_size)
    outside = (
        char["x1"] <= 0
        or char["x0"] >= page.width
        or char["bottom"] <= 0
        or char["top"] >= page.height
    )
    return bool(white or small or outside)


def _filtered(page: Page, key: Callable[[dict[str, Any]], int], value: int) -> Page:
    return page.filter(lambda obj: key(obj) == value)


def _lines(part: Page, region: int, median_size: float) -> list[Line]:
    """From top to bottom. Hidden characters on a visible line make a line of their own."""
    result = []
    for hidden in (False, True):
        shown = _filtered(part, lambda obj: _suspect(obj, median_size, part), hidden)
        for raw in shown.extract_text_lines():
            chars = [c for c in raw["chars"] if not c["text"].isspace()]
            result.append(
                Line(
                    text=raw["text"],
                    page=part.page_number,
                    region=region,
                    top=raw["top"],
                    bottom=raw["bottom"],
                    size=round(max(c["size"] for c in chars), 1),
                    bold=all("bold" in c["fontname"].lower() for c in chars),
                    hidden=hidden,
                )
            )
    return sorted(result, key=lambda line: line.top)


def _split_columns(part: Page, median_size: float) -> list[Page]:
    """The area above the columns, the left column and the right one; or `part` as it is.

    The columns start below the last visible word that crosses or nearly touches the page middle.
    """
    shown = _filtered(part, lambda obj: _suspect(obj, median_size, part), False)
    chars = [c for c in shown.chars if not c["text"].isspace()]
    if not chars:
        return [part]
    middle = part.width / 2
    margin = statistics.median(c["size"] for c in chars) / 2
    crossing = [
        w["bottom"]
        for w in shown.extract_words()
        if w["x0"] < middle + margin and w["x1"] > middle - margin
    ]
    cut = max(crossing, default=0)

    def column(obj: dict[str, Any]) -> int:
        if _mid_y(obj) <= cut:
            return 0
        return 1 if _mid_x(obj) < middle else 2

    # With nothing on the right there are no columns, and a short last line stays in its paragraph.
    if all(column(c) != 2 for c in chars):
        return [part]
    return [_filtered(part, column, n) for n in range(3)]


def _without_page_number(page: Page, median_size: float) -> Page:
    """Drops a visible line in the footer band that is nothing but digits."""
    shown = _filtered(page, lambda obj: _suspect(obj, median_size, page), False)
    boxes = [
        (line["x0"], line["top"], line["x1"], line["bottom"])
        for line in shown.extract_text_lines()
        if line["top"] >= FOOTER_START * page.height and line["text"].isdigit()
    ]
    return page.filter(
        lambda obj: _suspect(obj, median_size, page) or not any(_inside(obj, b) for b in boxes)
    )


def _table_item(page: Page, table: Table, median_size: float) -> TableItem:
    rows = tuple(tuple(cell or "" for cell in row) for row in table.extract())
    hidden = any(
        _suspect(c, median_size, page)
        for c in page.chars
        if not c["text"].isspace() and _in_cell(c, table)
    )
    return TableItem(page.page_number, rows, hidden)


def _in_cell(obj: dict[str, Any], table: Table) -> bool:
    """Not the table's bounding box: text beside its cells is not in the extracted rows."""
    return any(_inside(obj, cell) for cell in table.cells)


def _page_items(page: Page, median_size: float) -> list[Item]:
    tables = sorted(page.find_tables(STRICT_LINES), key=lambda t: t.bbox[1])
    beside_tables = page.filter(lambda obj: not any(_in_cell(obj, table) for table in tables))
    text = _without_page_number(beside_tables, median_size)
    items: list[Item] = []
    region = 0

    def tables_above(obj: dict[str, Any]) -> int:
        return sum(t.bbox[1] <= _mid_y(obj) for t in tables)

    for index in range(len(tables) + 1):
        band = _filtered(text, tables_above, index)
        # Columns are only looked for below the last table.
        for part in _split_columns(band, median_size) if index == len(tables) else [band]:
            items += _lines(part, region, median_size)
            region += 1
        if index < len(tables):
            items.append(_table_item(page, tables[index], median_size))
    return items
