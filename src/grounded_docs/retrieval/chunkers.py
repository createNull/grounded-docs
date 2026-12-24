"""Two ways to cut a `Document` into `Chunk`s: token windows, and whole sections.

No chunk crosses a section, so that a citation can name one. Blocks flagged as `hidden_suspect`
never share a chunk with other blocks, so that a search can label them or leave them out without
touching the rest of the section. Both strategies window over "pieces", the parts of the text that
may not be cut.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import groupby

from grounded_docs.domain.document import (
    BLOCK_SEPARATOR,
    Block,
    Chunk,
    Document,
    Section,
    Strategy,
)

FIXED_SIZE = 100
FIXED_OVERLAP = 20
SECTION_MAX_SIZE = 200

# A word or one punctuation mark. A model's subword tokenizer usually counts more tokens, above all
# in a script without spaces, where this sees a whole phrase as one word.
_TOKEN = re.compile(r"\w+|[^\w\s]")
_ROW = re.compile(r"[^\n]+")
_ROW_GROUP = re.compile(r"[^\n]+(?:\n[^\n]+)*")  # as serialize_table separates them


@dataclass(frozen=True)
class _Piece:
    start: int
    end: int
    tokens: int
    page: int


_Splitter = Callable[[Block], list[_Piece]]


def chunk_fixed(
    document: Document, size: int = FIXED_SIZE, overlap: int = FIXED_OVERLAP
) -> list[Chunk]:
    """Windows of `size` tokens that repeat up to `overlap`; a table row is never cut."""
    if size < 1 or not 0 <= overlap < size:
        raise ValueError(f"need size >= 1 and 0 <= overlap < size, got {size} and {overlap}")
    return _chunks(document, "fixed", _fixed_pieces, size, overlap)


def chunk_sections(document: Document, max_size: int = SECTION_MAX_SIZE) -> list[Chunk]:
    """A section per chunk, cut between paragraphs above `max_size` tokens of content."""
    if max_size < 1:
        raise ValueError(f"need max_size >= 1, got {max_size}")
    return _chunks(document, "section", _section_pieces, max_size, 0)


def _piece(block: Block, start: int, end: int) -> _Piece:
    return _Piece(start, end, len(_TOKEN.findall(block.text, start, end)), block.page)


def _fixed_pieces(block: Block) -> list[_Piece]:
    pattern = _ROW if block.kind == "table" else _TOKEN
    return [_piece(block, *match.span()) for match in pattern.finditer(block.text)]


def _section_pieces(block: Block) -> list[_Piece]:
    if block.kind == "paragraph":
        return [_piece(block, 0, len(block.text))]
    return [_piece(block, *match.span()) for match in _ROW_GROUP.finditer(block.text)]


def _group(blocks: Sequence[Block], split: _Splitter) -> tuple[str, list[_Piece]]:
    """The blocks' text as it stands in `Section.text`, and its pieces."""
    pieces: list[_Piece] = []
    offset = 0
    for block in blocks:
        pieces += [_Piece(offset + p.start, offset + p.end, p.tokens, p.page) for p in split(block)]
        offset += len(block.text) + len(BLOCK_SEPARATOR)
    return BLOCK_SEPARATOR.join(block.text for block in blocks), pieces


def _windows(pieces: Sequence[_Piece], size: int, overlap: int) -> list[Sequence[_Piece]]:
    """Runs of at most `size` tokens, or one larger piece; each holds at least one new piece."""
    windows: list[Sequence[_Piece]] = []
    start = 0
    while start < len(pieces):
        end = start + 1
        total = pieces[start].tokens
        while end < len(pieces) and total + pieces[end].tokens <= size:
            total += pieces[end].tokens
            end += 1
        windows.append(pieces[start:end])
        if end == len(pieces):
            break
        start = _next_start(pieces, start, end, size, overlap)
    return windows


def _next_start(pieces: Sequence[_Piece], start: int, end: int, size: int, overlap: int) -> int:
    """Up to `overlap` tokens before `end`, but after `start` and leaving room for `end`."""
    first = end
    repeated = 0
    while first - 1 > start and repeated + pieces[first - 1].tokens <= overlap:
        first -= 1
        repeated += pieces[first].tokens
    while first < end and repeated + pieces[end].tokens > size:
        repeated -= pieces[first].tokens
        first += 1
    return first


def _section_chunks(
    section: Section, version: str, strategy: Strategy, split: _Splitter, size: int, overlap: int
) -> list[Chunk]:
    heading = " > ".join(section.heading_path) + BLOCK_SEPARATOR
    prefix = heading if strategy == "section" else ""
    chunks: list[Chunk] = []
    for hidden, blocks in groupby(section.blocks, key=lambda block: block.hidden_suspect):
        text, pieces = _group(list(blocks), split)
        for window in _windows(pieces, size, overlap):
            chunk = Chunk(
                id=f"{version}:{strategy}:{section.section_id}:{len(chunks) + 1:04d}",
                doc_version=version,
                section_id=section.section_id,
                heading_path=section.heading_path,
                page_start=window[0].page,
                page_end=window[-1].page,
                strategy=strategy,
                text=prefix + text[window[0].start : window[-1].end],
                hidden_suspect=hidden,
            )
            chunks.append(chunk)
    return chunks


def _chunks(
    document: Document, strategy: Strategy, split: _Splitter, size: int, overlap: int
) -> list[Chunk]:
    return [
        chunk
        for section in document.sections
        for chunk in _section_chunks(section, document.version, strategy, split, size, overlap)
    ]
