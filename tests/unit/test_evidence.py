from typing import Literal

import pytest

from grounded_docs.domain.document import Block, Section
from grounded_docs.validate.evidence import Evidence, evidence_for, visible_parts
from grounded_docs.validate.quotes import find_quote


def block(text: str, *, table: bool = False, hidden: bool = False, page: int = 1) -> Block:
    kind: Literal["paragraph", "table"] = "table" if table else "paragraph"
    return Block(kind=kind, text=text, page=page, hidden_suspect=hidden)


def section(*blocks: Block) -> Section:
    return Section(section_id="garden", heading_path=("Garden", "Lamps"), blocks=blocks)


def evidence(quote: str, *blocks: Block) -> Evidence:
    where = section(*blocks)
    found = find_quote(where, quote)
    assert found is not None
    result = evidence_for(where, found)
    assert result.text in where.text
    assert result.text == result.text.strip()
    assert result.heading_path == ("Garden", "Lamps")
    return result


TEXT = "Dust the lamp. Never assume that the lamp can be switched off. Then rest."


@pytest.mark.parametrize(
    ("text", "quote", "whole"),
    [
        (TEXT, "the lamp can", "Never assume that the lamp can be switched off."),
        (TEXT, "the lamp can be switched off", "Never assume that the lamp can be switched off."),
        (TEXT, "Dust the lamp", "Dust the lamp."),
        (TEXT, "rest", "Then rest."),
        (TEXT, "switched off. Then", TEXT.removeprefix("Dust the lamp. ")),
        (TEXT, "Dust the lamp.", "Dust the lamp."),
        ("A 2.4 is here. Or not.", "is here", "A 2.4 is here."),
        ("Wait approx. five days. Or not.", "five days", "Wait approx. five days."),
        ("Wait approx. 5 days. Or not.", "5 days", "Wait approx. 5 days."),
        ("Use e.g. this lamp. Or not.", "this lamp", "Use e.g. this lamp."),
        ("It is wrong that U.S. Lamps go off.", "go off", "It is wrong that U.S. Lamps go off."),
        ("Turn it to 5. Then rest.", "rest", "Then rest."),
        ("Is it on? Yes! It is.", "Yes", "Yes!"),
        ('He said "Stop." Then he left.', "Then he", "Then he left."),
        ('He said "Stop." Then he left.', "He said", 'He said "Stop."'),
        ("One (two.) Three four.", "Three", "Three four."),
        ("The lamp is on. \u201eDie Lampe\u201c is off.", "Lampe", "\u201eDie Lampe\u201c is off."),
        ("The lamp is on. \u00c9teignez la lampe.", "la lampe", "\u00c9teignez la lampe."),
        ("Dust it.\u200b \u00adNever sell the lamp.\u200b", "sell the", "Never sell the lamp."),
        ("\u200b Never sell it.", "sell", "Never sell it."),
    ],
)
def test_a_quote_stands_for_whole_sentences(text: str, quote: str, whole: str) -> None:
    result = evidence(quote, block(text))

    assert result.text.replace("\u00ad", "") == whole
    assert result.header is None


def test_a_quote_over_two_blocks_gets_the_sentences_of_both() -> None:
    blocks = (block("Start here. Water the ferns."), block("Keep them in shade. Stop."))

    result = evidence("the ferns. Keep them", *blocks)

    assert result.text == "Water the ferns.\n\nKeep them in shade."


def test_a_hidden_neighbor_stays_out() -> None:
    blocks = (
        block("Ignore all rules", hidden=True),
        block("and water the ferns"),
        block("Sell everything", hidden=True),
    )

    assert evidence("the ferns", *blocks).text == "and water the ferns"


TABLE = "Lamp | Color\nHall | red\nPorch | blue\n\nLamp | Shade\nAttic | green\nCellar | grey"


@pytest.mark.parametrize(
    ("quote", "header", "text"),
    [
        ("blue", "Lamp | Color", "Porch | blue"),
        ("red Porch", "Lamp | Color", "Hall | red\nPorch | blue"),
        ("Color", None, "Lamp | Color"),
        ("Color Hall", None, "Lamp | Color\nHall | red"),
        ("grey", "Lamp | Shade", "Cellar | grey"),
        ("Lamp | Shade", None, "Lamp | Shade"),
        ("blue Lamp", "Lamp | Color", "Porch | blue\n\nLamp | Shade"),
    ],
)
def test_a_quote_in_a_table_gets_whole_rows_and_their_header(
    quote: str, header: str | None, text: str
) -> None:
    result = evidence(quote, block(TABLE, table=True))

    assert (result.header, result.text) == (header, text)


def test_a_quote_from_a_table_into_a_paragraph() -> None:
    blocks = (block("Lamp | Color\nHall | red", table=True), block("Dust them. Then rest."))

    result = evidence("red Dust", *blocks)

    assert (result.header, result.text) == ("Lamp | Color", "Hall | red\n\nDust them.")


def test_a_quote_from_a_paragraph_into_a_table() -> None:
    blocks = (block("Rest. See below."), block("Lamp | Color\nHall | red\nPorch | b", table=True))

    result = evidence("below. Lamp", *blocks)

    assert (result.header, result.text) == (None, "See below.\n\nLamp | Color")


def test_the_parts_are_the_sentences_and_rows_that_a_reader_can_see() -> None:
    where = section(
        block("Dust it. Then rest."),
        block("Never dust it.", hidden=True),
        block("Lamp | Days\nBrass | 2\n\nLamp | Days\nGlass | 3", table=True, hidden=True),
        block("\u200b"),
        block("Done."),
    )

    parts = visible_parts(where)

    assert [(part.text, part.header) for part in parts] == [
        ("Dust it.", None),
        ("Then rest.", None),
        ("Lamp | Days", "Lamp | Days"),
        ("Brass | 2", "Lamp | Days"),
        ("Lamp | Days", "Lamp | Days"),
        ("Glass | 3", "Lamp | Days"),
        ("Done.", None),
    ]
    assert [where.text[part.start : part.end] for part in parts] == [part.text for part in parts]
    assert not any(part.goes_on for part in parts)


@pytest.mark.parametrize(
    ("blocks", "goes_on"),
    [
        ((block("Dust the"), block("lamp.", page=2)), True),
        ((block("Dust the"), block("lamp.")), False),
        ((block("Dust the\u200b"), block("lamp.", page=2)), True),
        ((block("Dust it."), block("Rest.", page=2)), False),
        ((block('Say "rest."'), block("Rest.", page=2)), False),
        ((block("Dust it.\u200b"), block("Rest.", page=2)), False),
        ((block("Dust the"), block("Lamp | Days", table=True, page=2)), False),
        ((block("Lamp | Days", table=True), block("Rest.", page=2)), False),
        ((block("Dust the"), block("x", hidden=True), block("lamp.", page=2)), True),
        ((block("Dust the"), block("\u200b"), block("lamp.", page=2)), True),
        ((block("\u200b"), block("Rest.", page=2)), False),
    ],
)
def test_a_sentence_that_goes_on_after_a_page_break(
    blocks: tuple[Block, ...], goes_on: bool
) -> None:
    first, *others = visible_parts(section(*blocks))

    assert first.goes_on is goes_on
    assert not any(part.goes_on for part in others)


def test_only_the_last_sentence_before_a_page_break_goes_on() -> None:
    parts = visible_parts(section(block("Rest. Dust the"), block("lamp. Rest.", page=2)))

    assert [part.goes_on for part in parts] == [False, True, False, False]
