import pytest
from pydantic import ValidationError

from grounded_docs.domain.document import Block, Document, Section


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
