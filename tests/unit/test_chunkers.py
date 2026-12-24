import re
from collections.abc import Callable
from functools import cache
from pathlib import Path

import pytest

from grounded_docs.domain.document import BLOCK_SEPARATOR, Block, Chunk, Document, Section
from grounded_docs.ingest.pdf import ROWS_PER_GROUP, PdfSource, serialize_table
from grounded_docs.retrieval.chunkers import chunk_fixed, chunk_sections

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus" / "build"
VERSIONS = ("v1", "v2")


def tokens(text: str) -> list[str]:
    """The tokenizer as specified: a word, or one punctuation mark."""
    return re.findall(r"\w+|[^\w\s]", text)


def para(text: str, page: int = 1, hidden: bool = False) -> Block:
    return Block(kind="paragraph", text=text, page=page, hidden_suspect=hidden)


def table(text: str, page: int = 1, hidden: bool = False) -> Block:
    return Block(kind="table", text=text, page=page, hidden_suspect=hidden)


def document(*blocks: Block, version: str = "v1") -> Document:
    section = Section(section_id="top/sub", heading_path=("Top", "Sub"), blocks=blocks)
    return Document(version=version, sections=(section,))


def texts(chunks: list[Chunk]) -> list[str]:
    return [chunk.text for chunk in chunks]


def contents(chunks: list[Chunk]) -> list[str]:
    """Section chunks without their heading prefix."""
    result = []
    for chunk in chunks:
        prefix = " > ".join(chunk.heading_path) + BLOCK_SEPARATOR
        assert chunk.text.startswith(prefix)
        result.append(chunk.text.removeprefix(prefix))
    return result


def test_fixed_windows_overlap_by_tokens() -> None:
    doc = document(para("a b c d e f g h i j"))
    assert texts(chunk_fixed(doc, size=4, overlap=1)) == ["a b c d", "d e f g", "g h i j"]
    assert texts(chunk_fixed(doc, size=4, overlap=0)) == ["a b c d", "e f g h", "i j"]


def test_fixed_counts_punctuation_and_keeps_the_original_spacing() -> None:
    doc = document(para("Set x-y  now."), para("Done."))
    assert texts(chunk_fixed(doc, size=5, overlap=0)) == ["Set x-y  now", ".\n\nDone."]


def test_overlap_is_reduced_when_a_large_row_would_not_fit() -> None:
    doc = document(para("a b c d"), table("e f g h i"))
    assert texts(chunk_fixed(doc, size=6, overlap=3)) == ["a b c d", "d\n\ne f g h i"]
    assert texts(chunk_fixed(doc, size=5, overlap=3)) == ["a b c d", "e f g h i"]


def test_an_oversized_row_gets_a_chunk_of_its_own() -> None:
    doc = document(table("a\nb c d e f\ng"))
    assert texts(chunk_fixed(doc, size=2, overlap=1)) == ["a", "b c d e f", "g"]


def test_fixed_never_splits_a_table_row() -> None:
    rows = "K | V\na | 1\nb | 2\n\nK | V\nc | 3"
    assert texts(chunk_fixed(document(table(rows)), size=2, overlap=1)) == [
        "K | V",
        "a | 1",
        "b | 2",
        "K | V",
        "c | 3",
    ]


def test_section_splits_at_paragraphs_above_the_maximum() -> None:
    doc = document(para("a b c"), para("d e f"), para("g h i j k l m"), para("n"))
    chunks = chunk_sections(doc, max_size=6)
    assert contents(chunks) == ["a b c\n\nd e f", "g h i j k l m", "n"]
    assert chunks[0].text == "Top > Sub\n\na b c\n\nd e f"
    assert contents(chunk_sections(doc, max_size=100)) == [doc.sections[0].text]


def test_section_splits_a_table_only_between_row_groups() -> None:
    rows = [["K", "V"], *([f"k{n}", "x"] for n in range(ROWS_PER_GROUP + 2))]
    text = serialize_table(rows)
    groups = text.split("\n\n")
    assert len(groups) == 2
    assert contents(chunk_sections(document(table(text)), max_size=1)) == groups


@pytest.mark.parametrize("chunker", [chunk_fixed, chunk_sections])
def test_hidden_text_never_shares_a_chunk_with_visible_text(
    chunker: Callable[[Document], list[Chunk]],
) -> None:
    doc = document(
        para("seen one"), para("unseen two", hidden=True), table("seen | three"), para("four")
    )
    chunks = chunker(doc)
    assert [c.hidden_suspect for c in chunks] == [False, True, False]
    assert [c.text.removeprefix("Top > Sub\n\n") for c in chunks] == [
        "seen one",
        "unseen two",
        "seen | three\n\nfour",
    ]


def test_overlap_does_not_cross_flag_groups() -> None:
    doc = document(para("a b c"), para("d e f", hidden=True))
    assert texts(chunk_fixed(doc, size=2, overlap=1)) == ["a b", "b c", "d e", "e f"]


def test_pages_are_those_of_the_chunk() -> None:
    doc = document(para("a b", page=3), para("c d", page=4), para("e f", page=5))
    fixed = chunk_fixed(doc, size=3, overlap=0)
    assert [(c.page_start, c.page_end) for c in fixed] == [(3, 4), (4, 5)]
    by_section = chunk_sections(doc, max_size=4)
    assert [(c.page_start, c.page_end) for c in by_section] == [(3, 4), (5, 5)]


def test_provenance_and_ids() -> None:
    doc = document(para("a b"), para("c d", hidden=True), version="v7")
    first, second = chunk_fixed(doc)
    assert first == Chunk(
        id="v7:fixed:top/sub:0001",
        doc_version="v7",
        section_id="top/sub",
        heading_path=("Top", "Sub"),
        page_start=1,
        page_end=1,
        strategy="fixed",
        text="a b",
        hidden_suspect=False,
    )
    assert second.id == "v7:fixed:top/sub:0002"
    assert [c.id for c in chunk_sections(doc)] == [
        "v7:section:top/sub:0001",
        "v7:section:top/sub:0002",
    ]
    assert {c.strategy for c in chunk_sections(doc)} == {"section"}


def test_ids_sort_as_text_in_reading_order() -> None:
    chunks = chunk_fixed(document(para("a b c d e f g h i j k l")), size=1, overlap=0)
    assert len(chunks) == 12  # past 9, where an unpadded counter would sort wrongly
    assert [c.id for c in chunks] == sorted(c.id for c in chunks)


def test_an_empty_section_gives_no_chunk() -> None:
    assert chunk_fixed(document()) == []
    assert chunk_sections(document()) == []


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (-1, 0), (5, -1), (5, 5), (5, 6)])
def test_invalid_fixed_sizes(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        chunk_fixed(document(para("a")), size=size, overlap=overlap)


@pytest.mark.parametrize("max_size", [0, -1])
def test_invalid_section_size(max_size: int) -> None:
    with pytest.raises(ValueError):
        chunk_sections(document(para("a")), max_size=max_size)


# --- properties on the corpus ---

TINY = [(size, overlap) for size in range(1, 11) for overlap in range(size)]
FIXED_SIZES = [*TINY, (25, 24), (50, 10), (100, 20), (200, 50), (1000, 0)]
SECTION_SIZES = [*range(1, 11), 25, 50, 100, 200, 1000]


@cache
def corpus(version: str) -> Document:
    return PdfSource(CORPUS / f"docs-{version}.pdf", version).load()


def by_section(chunks: list[Chunk]) -> dict[str, list[Chunk]]:
    result: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        result.setdefault(chunk.section_id, []).append(chunk)
    return result


def table_lines(section: Section) -> list[str]:
    return [
        line
        for block in section.blocks
        if block.kind == "table"
        for line in block.text.split("\n")
        if line
    ]


def row_spans(section: Section) -> list[tuple[int, int]]:
    """The token positions, within the section, that each table row covers."""
    spans = []
    position = 0
    for block in section.blocks:
        for line in block.text.split("\n"):
            end = position + len(tokens(line))
            if block.kind == "table":
                spans.append((position, end))
            position = end
    return spans


def covers(section: Section, chunks: list[Chunk], overlap: int) -> bool:
    """Whether the chunks can be laid in order over the section's tokens without a gap, each
    adding something new, repeating at most `overlap` tokens and cutting no table row.

    Repeated words allow several layouts, so every reachable end position is followed.
    """
    whole = tokens(section.text)
    rows = row_spans(section)

    def cuts_a_row(position: int) -> bool:
        return any(low < position < high for low, high in rows)

    ends = {0}
    for chunk in chunks:
        part = tokens(chunk.text)
        ends = {
            end
            for previous in ends
            for end in range(previous + 1, min(previous + len(part), len(whole)) + 1)
            if previous - (end - len(part)) <= overlap
            and whole[max(end - len(part), 0) : end] == part
            and not cuts_a_row(end - len(part))
            and not cuts_a_row(end)
        }
    return len(whole) in ends


@pytest.mark.parametrize("version", VERSIONS)
def test_fixed_chunks_cover_each_corpus_section(version: str) -> None:
    document_ = corpus(version)
    for size, overlap in FIXED_SIZES:
        chunks = by_section(chunk_fixed(document_, size, overlap))
        for section in document_.sections:
            own = chunks.get(section.section_id, [])
            where = (section.section_id, size, overlap)
            assert covers(section, own, overlap), where
            rows = table_lines(section)
            for chunk in own:
                assert chunk.text in section.text, where
                assert len(tokens(chunk.text)) <= size or chunk.text in rows, where
            for row in rows:
                assert any(row in c.text.split("\n") for c in own), where


@pytest.mark.parametrize("version", VERSIONS)
def test_section_chunks_rebuild_each_corpus_section(version: str) -> None:
    document_ = corpus(version)
    for max_size in SECTION_SIZES:
        chunks = by_section(chunk_sections(document_, max_size))
        for section in document_.sections:
            own = contents(chunks.get(section.section_id, []))
            where = (section.section_id, max_size)
            assert BLOCK_SEPARATOR.join(own) == section.text, where
            whole_pieces = [b.text for b in section.blocks if b.kind == "paragraph"]
            whole_pieces += [
                g for b in section.blocks if b.kind == "table" for g in b.text.split("\n\n")
            ]
            for content in own:
                assert len(tokens(content)) <= max_size or content in whole_pieces, where
            for row in table_lines(section):
                assert any(row in content.split("\n") for content in own), where


@pytest.mark.parametrize("version", VERSIONS)
def test_corpus_provenance(version: str) -> None:
    document_ = corpus(version)
    sections = {s.section_id: s for s in document_.sections}
    chunks = [*chunk_fixed(document_), *chunk_sections(document_)]
    assert {c.section_id for c in chunks} == {s.section_id for s in document_.sections if s.blocks}
    for chunk in chunks:
        section = sections[chunk.section_id]
        content = chunk.text.removeprefix(" > ".join(section.heading_path) + BLOCK_SEPARATOR)
        inside = [b for b in section.blocks if b.hidden_suspect == chunk.hidden_suspect]
        assert chunk.doc_version == version
        assert chunk.heading_path == section.heading_path
        assert content in BLOCK_SEPARATOR.join(b.text for b in inside)
        assert {chunk.page_start, chunk.page_end} <= {b.page for b in inside}


def test_ids_are_unique_over_strategies_and_versions() -> None:
    ids = [
        chunk.id
        for version in VERSIONS
        for chunks in (chunk_fixed(corpus(version), 5, 2), chunk_sections(corpus(version), 5))
        for chunk in chunks
    ]
    assert len(ids) == len(set(ids)) > 0
