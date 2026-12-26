from typing import Any

import pytest
from pydantic import ValidationError

from grounded_docs.domain.document import (
    Block,
    Chunk,
    Document,
    Section,
    Strategy,
    heading_prefix,
)


def block(text: str, *, hidden: bool = False, page: int = 1) -> Block:
    return Block(kind="paragraph", text=text, page=page, hidden_suspect=hidden)


def section(section_id: str, *blocks: Block) -> Section:
    return Section(section_id=section_id, heading_path=(section_id,), blocks=blocks)


def test_section_text_joins_blocks_and_includes_hidden_ones() -> None:
    built = section("a", block("one"), block("two", hidden=True), block("three"))
    assert built.text == "one\n\ntwo\n\nthree"


def test_duplicate_section_ids_are_rejected() -> None:
    with pytest.raises(ValidationError, match="section IDs are not unique"):
        Document(version="v1", sections=(section("a"), section("a")))


def test_page_zero_is_rejected() -> None:
    with pytest.raises(ValidationError, match="page"):
        block("one", page=0)


def test_empty_text_is_rejected() -> None:
    with pytest.raises(ValidationError, match="text"):
        block("")


def chunk(**changes: Any) -> Chunk:
    fields: dict[str, Any] = {
        "id": "a-1",
        "doc_version": "v1",
        "section_id": "a",
        "heading_path": ("A",),
        "page_start": 2,
        "page_end": 2,
        "strategy": "fixed",
        "text": "one",
        "hidden_suspect": False,
    }
    return Chunk(**(fields | changes))


def test_chunk_on_one_page_is_accepted() -> None:
    assert chunk().page_end == 2


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"page_end": 1}, "page_end 1 is before page_start 2"),
        ({"page_start": 0}, "page_start"),
        ({"strategy": "other"}, "strategy"),
        ({"heading_path": ()}, "heading_path"),
        ({"text": ""}, "text"),
    ],
)
def test_invalid_chunk_is_rejected(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        chunk(**changes)


@pytest.mark.parametrize(
    ("strategy", "prefix"), [("fixed", ""), ("section", "A > B\n\n")], ids=["fixed", "section"]
)
def test_section_text_of_a_chunk_is_without_the_heading_prefix(
    strategy: Strategy, prefix: str
) -> None:
    assert heading_prefix(("A", "B"), strategy) == prefix
    built = chunk(heading_path=("A", "B"), strategy=strategy, text=prefix + "one")
    assert built.section_text == "one"


def test_the_fingerprint_ignores_pages_cuts_white_space_and_unseen_characters() -> None:
    one = section("a", block("The lamp is on.  It is\nwarm."))
    other = section("b", block("The lamp\u200b is on.", page=2), block("It is warm.", page=3))

    assert one.fingerprint == other.fingerprint


@pytest.mark.parametrize(
    "blocks",
    [
        pytest.param((block("The lamp is off."), block("Warm", hidden=True)), id="a-word"),
        pytest.param((block("The lamp is on."), block("Warm")), id="a-hidden-flag"),
        pytest.param((block("The lamp is"), block("on. Warm", hidden=True)), id="moved-to-hidden"),
        pytest.param((block("The lamp is on.Wa"), block("rm", hidden=True)), id="another-border"),
    ],
)
def test_the_fingerprint_sees_what_a_reader_would(blocks: tuple[Block, ...]) -> None:
    original = section("a", block("The lamp is on."), block("Warm", hidden=True))

    assert section("a", *blocks).fingerprint != original.fingerprint


def test_the_fingerprint_sees_the_end_of_a_table_row() -> None:
    one = Block(kind="table", text="Basic | 5\nnew Pro | 9", page=1, hidden_suspect=False)
    other = one.model_copy(update={"text": "Basic | 5 new\nPro | 9"})
    cut = (one.model_copy(update={"text": line}) for line in one.text.split("\n"))

    assert section("a", one).fingerprint != section("a", other).fingerprint
    assert section("a", one).fingerprint == section("a", *cut).fingerprint


def _table(text: str, page: int = 1) -> Block:
    return Block(kind="table", text=text, page=page, hidden_suspect=False)


def test_the_fingerprint_ignores_a_header_row_that_stands_again() -> None:
    whole = section("a", _table("Plan | Days\nBasic | 5\nPro | 9"))
    groups = section("a", _table("Plan | Days\nBasic | 5\n\nPlan | Days\nPro | 9"))
    pages = section("a", _table("Plan | Days\nBasic | 5"), _table("Plan | Days\nPro | 9", 2))

    assert whole.fingerprint == groups.fingerprint == pages.fingerprint


@pytest.mark.parametrize("between", [block("And:"), _table("Region | City\nWest | Ghent")])
def test_the_fingerprint_sees_the_header_row_of_another_table(between: Block) -> None:
    first = _table("Plan | Days\nBasic | 5")

    with_header = section("a", first, between, _table("Plan | Days\nPro | 9"))
    without = section("a", first, between, _table("Pro | 9"))

    assert with_header.fingerprint != without.fingerprint


def test_the_fingerprint_of_hidden_text_is_another_one() -> None:
    shown, hidden = section("a", block("Warm")), section("a", block("Warm", hidden=True))

    assert shown.fingerprint != hidden.fingerprint
