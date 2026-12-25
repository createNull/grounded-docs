"""The text that a quote stands for: whole sentences and whole table rows.

A model can cut a quote so that it says the opposite, for example by leaving out a "Never".
"""

import re
from dataclasses import dataclass

from grounded_docs.domain.document import BLOCK_SEPARATOR, Block, Section
from grounded_docs.domain.text import visible_text
from grounded_docs.validate.quotes import FoundQuote, touched_blocks

_MARKS = "\"'\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f\u00ab\u00bb\u2039\u203a"
_CLOSING = re.escape(_MARKS + ")]}")
_OPENING = re.escape(_MARKS + "([{\u00a1\u00bf")
# Group 1 is the space between two sentences, if an uppercase letter comes after it. Not after one
# letter, as in "U.S. Customers".
_SENTENCE_END = re.compile(rf"(?<!\b[^\W\d_])[.!?][{_CLOSING}]*(\s+)(?=(?:[{_OPENING}]\s*)*(\S))")


@dataclass(frozen=True)
class Evidence:
    heading_path: tuple[str, ...]
    header: str | None  # the first row of the table that the quote is in, unless the text has it
    text: str  # the whole sentences or table rows that the quote touches, as in `Section.text`


def _sentence_breaks(text: str) -> list[tuple[int, int]]:
    """For each place between two sentences: where the one ends and where the next one starts."""
    # Else a character that nobody sees could hide the end of a sentence.
    positions = [i for i, character in enumerate(text) if visible_text(character)]
    seen = "".join(text[i] for i in positions)
    return [
        (positions[found.start(1) - 1] + 1, positions[found.end(1)])
        for found in _SENTENCE_END.finditer(seen)
        if found.group(2).isupper()
    ]


def _start(block: Block, position: int) -> int:
    """Where the sentence or row starts that holds `position`."""
    if block.kind == "table":
        return block.text.rfind("\n", 0, position) + 1
    starts = [start for _, start in _sentence_breaks(block.text) if start <= position]
    return max(starts, default=0)


def _end(block: Block, position: int) -> int:
    """Where the sentence or row ends that holds the text before `position`."""
    if block.kind == "table":
        end = block.text.find("\n", position)
        return len(block.text) if end < 0 else end
    ends = [end for end, _ in _sentence_breaks(block.text) if end >= position]
    return min(ends, default=len(block.text))


def _header(block: Block, row: int) -> str | None:
    """The header row for the row that starts at `row`; None if that row is the header."""
    if block.kind != "table":
        return None
    # A table that continues in the next column has several parts, each with its own header.
    part = block.text.rfind(BLOCK_SEPARATOR, 0, row)
    part = 0 if part < 0 else part + len(BLOCK_SEPARATOR)
    return None if row <= part else block.text[part:].split("\n", 1)[0].strip()


def _blank(character: str) -> bool:
    return character.isspace() or not visible_text(character)


def evidence_for(section: Section, found: FoundQuote) -> Evidence:
    """It never goes beyond the blocks of the quote: a neighbor can be a hidden paragraph."""
    blocks = touched_blocks(section, found.start, found.end - 1)
    (first_at, first), (last_at, last) = blocks[0], blocks[-1]
    row = _start(first, found.start - first_at)
    start = first_at + row
    end = last_at + _end(last, found.end - last_at)
    text = section.text
    while start < end and _blank(text[start]):
        start += 1
    while start < end and _blank(text[end - 1]):
        end -= 1
    return Evidence(
        heading_path=section.heading_path, header=_header(first, row), text=text[start:end]
    )
