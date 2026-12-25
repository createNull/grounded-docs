"""Where a quote stands in a section."""

import re
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import islice

from grounded_docs.domain.document import BLOCK_SEPARATOR, Block, Section
from grounded_docs.domain.text import visible_text

# Between two characters of a word, a number or a compound. Else "5 days" would be found in
# "365 days", "1.5 days" and "3-5 days", and "supported" in "unsupported". In a script without
# spaces, a quote then has to begin and end at a punctuation mark.
_DASH = "[-\u2010\u2011\u2012\u2013\u2212]"  # not the long ones, which also stand between clauses
_INSIDE_A_WORD = re.compile(
    r"(?<=\w)(?=\w)"
    r"|(?<=[.,])(?=\d)|(?<=\d)(?=[.,]\d)"
    rf"|(?<=\w{_DASH})(?=\w)|(?<=\w)(?={_DASH}\w)|(?<={_DASH})(?=\d)"
)
# A model often writes the plain mark for the typographic one. One character for one.
_PLAIN_MARKS = str.maketrans(
    {
        **dict.fromkeys("\u2018\u2019\u201a\u201b\u2032", "'"),
        **dict.fromkeys("\u201c\u201d\u201e\u201f\u2033\u00ab\u00bb", '"'),
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
    }
)


@dataclass(frozen=True)
class FoundQuote:
    start: int  # `Section.text[start:end]` is the quote as it stands there
    end: int
    page: int  # where it starts
    hidden: bool  # it touches a paragraph that a reader of the PDF may not see


def _comparable(text: str) -> tuple[str, list[int]]:
    """The text as it is compared, and for each of its characters the position in `text`."""
    characters: list[str] = []
    positions: list[int] = []
    for position, character in enumerate(text):
        if not visible_text(character):
            continue
        if not character.isspace():
            folded = character.casefold()  # can be several characters: "ß" gives "ss"
        elif characters[-1:] != [" "]:
            folded = " "
        else:
            continue
        characters += folded
        positions += [position] * len(folded)
    return "".join(characters), positions


def _places(text: str, quote: str) -> Iterator[tuple[int, int]]:
    """The first and the last position of the quote, for each place in `text` that has it."""
    needle = _comparable(quote)[0].translate(_PLAIN_MARKS).strip(' "')
    # A quote of only marks or spaces would be found everywhere.
    if not any(character.isalnum() for character in needle):
        return
    compared, positions = _comparable(text)
    plain = compared.translate(_PLAIN_MARKS)
    start = plain.find(needle)
    while start >= 0:
        end = start + len(needle)
        if not (_INSIDE_A_WORD.match(compared, start) or _INSIDE_A_WORD.match(compared, end)):
            yield positions[start], positions[end - 1]
        start = plain.find(needle, start + 1)


def touched_blocks(section: Section, first: int, last: int) -> list[tuple[int, Block]]:
    """The blocks that hold a part of `Section.text[first : last + 1]`, each with its position."""
    touched: list[tuple[int, Block]] = []
    start = 0
    for block in section.blocks:
        if start <= last and first < start + len(block.text):
            touched.append((start, block))
        start += len(block.text) + len(BLOCK_SEPARATOR)
    return touched


def _found(section: Section, quote: str) -> Iterator[FoundQuote]:
    for first, last in _places(section.text, quote):
        blocks = [block for _, block in touched_blocks(section, first, last)]
        yield FoundQuote(
            start=first,
            end=last + 1,
            page=blocks[0].page,
            # Not a table: one suspect cell flags all of it.
            hidden=any(b.hidden_suspect and b.kind == "paragraph" for b in blocks),
        )


def visible_places(section: Section, quote: str) -> list[FoundQuote]:
    """Where a reader can see the quote; the first places only, for a quote such as "a"."""
    return list(islice((found for found in _found(section, quote) if not found.hidden), 20))


def find_quote(section: Section, quote: str) -> FoundQuote | None:
    """The quote in the text of the section; the first place that a reader can see, if there is
    one. It may differ in white space, letter case, unseen characters and the kind of quotation
    marks and dashes. None if it is not there as whole words."""
    hidden = None
    for found in _found(section, quote):
        if not found.hidden:
            return found
        hidden = hidden or found
    return hidden
