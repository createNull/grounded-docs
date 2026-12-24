"""One version of a documentation set: sections in reading order, each with its blocks."""

from collections import Counter
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

BLOCK_SEPARATOR = "\n\n"

Strategy = Literal["fixed", "section"]
SearchMode = Literal["vector", "keyword", "hybrid"]


def heading_prefix(heading_path: tuple[str, ...], strategy: Strategy) -> str:
    """What a chunk's text starts with and its `Section.text` does not: the `section` strategy
    puts the heading path there, so that a search finds its words."""
    return " > ".join(heading_path) + BLOCK_SEPARATOR if strategy == "section" else ""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, str_min_length=1)


class Block(_Strict):
    """A paragraph, list item or table. It lies on one page, so a citation can name that page."""

    kind: Literal["paragraph", "table"]
    text: str
    page: int = Field(ge=1)
    hidden_suspect: bool  # some of its text is rendered so that a reader would not see it


class Section(_Strict):
    """A heading and the blocks up to the next heading, whatever the level of that heading."""

    section_id: str
    heading_path: tuple[str, ...] = Field(min_length=1)  # from the top-level heading down
    blocks: tuple[Block, ...]  # empty when another heading follows directly

    @property
    def text(self) -> str:
        """The text that citations quote from; it includes the hidden_suspect blocks."""
        return BLOCK_SEPARATOR.join(block.text for block in self.blocks)


class Document(_Strict):
    version: str
    sections: tuple[Section, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _section_ids_are_unique(self) -> Self:
        # A numbered suffix would hide the clash, but then an ID could move between versions.
        counts = Counter(section.section_id for section in self.sections)
        if repeated := sorted(i for i, n in counts.items() if n > 1):
            raise ValueError(f"section IDs are not unique: {repeated}")
        return self


class Chunk(_Strict):
    """A piece of one section, as it is searched for. One strategy makes all chunks of a set."""

    id: str  # unique across versions and strategies; sorts as text, so zero-pad any counter
    doc_version: str
    section_id: str
    heading_path: tuple[str, ...] = Field(min_length=1)
    page_start: int = Field(ge=1)
    page_end: int
    strategy: Strategy
    text: str
    hidden_suspect: bool

    @property
    def section_text(self) -> str:
        """The text as it stands in `Section.text`, so that a quote of it can be checked."""
        return self.text.removeprefix(heading_prefix(self.heading_path, self.strategy))

    @model_validator(mode="after")
    def _pages_are_in_order(self) -> Self:
        if self.page_end < self.page_start:
            raise ValueError(f"page_end {self.page_end} is before page_start {self.page_start}")
        return self


class ScoredChunk(_Strict):
    """A search result. A higher score is better, but its scale depends on the search mode, so
    scores of two modes cannot be compared."""

    chunk: Chunk
    score: float
