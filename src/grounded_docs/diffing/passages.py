"""The passages that a quote stands for, and whether another version has them too."""

from collections.abc import Collection, Sequence
from typing import NamedTuple

from grounded_docs.diffing.sections import headings, normalized
from grounded_docs.domain.document import Section
from grounded_docs.validate.evidence import Part, visible_parts
from grounded_docs.validate.quotes import visible_places


class Passage(NamedTuple):
    """A whole sentence or a table row, without white space that does not matter."""

    headings: tuple[str, ...]
    header: str | None  # the first row of its table, also for that row itself
    parts: tuple[str, ...]  # more than one if a page break cuts it

    @property
    def text(self) -> str:
        return " ".join(self.parts)


def _header(part: Part) -> str | None:
    return None if part.header is None else normalized(part.header)


def _passage(section: Section, sentence: Sequence[Part]) -> Passage:
    parts = tuple(normalized(part.text) for part in sentence)
    return Passage(headings(section), _header(sentence[0]), parts)


def _sentences(parts: Sequence[Part]) -> list[list[Part]]:
    """The parts, with those of a sentence that a page break cuts together."""
    sentences: list[list[Part]] = []
    goes_on = False
    for part in parts:
        if goes_on:
            sentences[-1].append(part)
        else:
            sentences.append([part])
        goes_on = part.goes_on
    return sentences


def passages_of(section: Section, quote: str) -> tuple[Passage, ...] | None:
    """The passages that a quote touches; None if a reader cannot see the quote there."""
    parts = visible_parts(section)
    found = [
        [part for part in parts if part.start < place.end and place.start < part.end]
        for place in visible_places(section, quote)
    ]
    if not found:
        return None
    # A quote of a whole sentence can also stand inside of a longer one before it.
    whole = (t for t in found if _passage(section, t).text == normalized(quote))
    cited = next(whole, found[0])
    return tuple(
        _passage(section, sentence)
        for sentence in _sentences(parts)
        if any(part in cited for part in sentence)
    )


def _times(passage: Passage, parts: Sequence[Part]) -> int:
    """How often the passage stands in the parts, whatever the place where a break cuts it."""
    times = 0
    for first in range(len(parts)):
        text = ""
        for part in parts[first:]:
            text = f"{text} {normalized(part.text)}".lstrip()
            if _header(part) != passage.header or not passage.text.startswith(text):
                break
            if text == passage.text:
                times += 1
                break
    return times


def stand_in(passages: Sequence[Passage], section: Section, other: Section | None) -> bool:
    """Whether the passages of `section` are in the other version of it too."""
    if other is None or headings(section) != headings(other):
        return False
    if section.fingerprint == other.fingerprint:
        return True
    here, there = visible_parts(section), visible_parts(other)
    # Two tables can have the same row: if one of them changes, the citation may be of that one.
    # But a header row stands above each group of rows.
    return all(_times(p, there) >= (1 if p.text == p.header else _times(p, here)) for p in passages)


def _is_among(passage: Passage, others: Collection[Passage]) -> bool:
    """Also as a part of another one: two list items look like one sentence that a break cuts."""
    return any(
        passage[:2] == other[:2]
        and (passage.text in (other.text, *other.parts) or other.text in passage.parts)
        for other in others
    )


def are_the_same(some: Collection[Passage], others: Collection[Passage]) -> bool:
    return all(_is_among(p, others) for p in some) and all(_is_among(p, some) for p in others)
