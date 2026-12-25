import pytest

from grounded_docs.domain.document import Block, Section
from grounded_docs.validate.quotes import find_quote, visible_places


def block(text: str, page: int = 1, *, table: bool = False, hidden: bool = False) -> Block:
    return Block(
        kind="table" if table else "paragraph", text=text, page=page, hidden_suspect=hidden
    )


def section(*blocks: tuple[str, int] | Block) -> Section:
    return Section(
        section_id="garden",
        heading_path=("Garden",),
        blocks=tuple(b if isinstance(b, Block) else block(*b) for b in blocks),
    )


def place(section: Section, quote: str) -> tuple[str, int] | None:
    found = find_quote(section, quote)
    return None if found is None else (section.text[found.start : found.end], found.page)


FERNS = section(("Water the Ferns every  Sunday.", 3), ("Keep them out of\nthe sun.", 4))


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("Water the Ferns", ("Water the Ferns", 3)),
        ("  water THE\n\tferns  ", ("Water the Ferns", 3)),
        ("every Sunday.", ("every  Sunday.", 3)),
        ("out of the sun.", ("out of\nthe sun.", 4)),
        ("Sunday. Keep them", ("Sunday.\n\nKeep them", 3)),
        ("Keep them", ("Keep them", 4)),
        ("Fe\u200brns ev\u00adery", ("Ferns every", 3)),
        ("e", None),  # only inside words
        ("ater the Ferns", None),
        ("Water the Fern", None),
        ("Water the roses", None),
        ("WatertheFerns", None),
    ],
)
def test_a_quote_is_the_text_of_the_section_and_its_first_page(
    quote: str, found: tuple[str, int] | None
) -> None:
    assert place(FERNS, quote) == found


def test_unseen_characters_of_the_section_stay_inside_the_quote() -> None:
    text = "\u200bThe la\u00admp is on.\u200b"
    assert place(section((text, 1)), "The lamp is on.") == ("The la\u00admp is on.", 1)


@pytest.mark.parametrize("quote", ["", "  ", "...", ".", "-- !", "\u200b"])
def test_a_quote_without_a_letter_or_digit_is_not_found(quote: str) -> None:
    assert place(section(("A lamp ... and -- more!", 1)), quote) is None


def test_the_page_is_right_after_many_blocks() -> None:
    lamps = section(*[(str(number), number) for number in range(10, 60)])
    assert [place(lamps, str(number)) for number in range(10, 60)] == [
        (str(number), number) for number in range(10, 60)
    ]


def test_the_first_of_several_places_is_taken() -> None:
    assert place(section(("The LAMP.", 1), ("The lamp.", 2)), "the lamp") == ("The LAMP", 1)


@pytest.mark.parametrize(
    ("quote", "found"),
    [
        ("STRASSE", "Straße"),
        ("straße", "Straße"),
        ("straße 5", "Straße 5"),
        ("Stras", None),  # ends inside the two characters of "ß"
        ("se 5", None),  # begins inside them
    ],
)
def test_casefold_that_makes_more_characters(quote: str, found: str | None) -> None:
    result = place(section(("Die Straße 5 ist offen.", 1)), quote)
    assert result == (None if found is None else (found, 1))


@pytest.mark.parametrize(
    ("text", "quote"),
    [
        ("after 365 days", "5 days"),
        ("after 365 days", "after 36"),
        ("after 1.5 days", "5 days"),
        ("after 1,5 days", "5 days"),
        ("after .5 days", "5 days"),
        ("after 3-5 days", "5 days"),
        ("after 3-5 days", "after 3"),
        ("after 3\u20135 days", "5 days"),
        ("at -5 degrees", "5 degrees"),
        ("at \u22125 degrees", "5 degrees"),
        ("at 99.92 percent", "at 99"),
        ("at 99.92 percent", "at 99.9"),
        ("It is disabled.", "abled"),
        ("a non-refundable order", "refundable order"),
        ("read_timeout = 30", "timeout = 30"),
        ("the prefix lamp_on_", "the prefix lamp_on"),
    ],
)
def test_a_part_of_a_word_or_number_is_not_a_quote(text: str, quote: str) -> None:
    assert place(section((text, 1)), quote) is None


@pytest.mark.parametrize(
    ("text", "quote", "found"),
    [
        (
            "The \u201cred\u201d lamp\u2019s bulb",
            'the "red" lamp\'s',
            "The \u201cred\u201d lamp\u2019s",
        ),
        ('The "red" lamp\'s bulb', "\u201cred\u201d lamp\u2019s", "red\" lamp's"),
        ("On Mondays \u2013 not Sundays", "Mondays - not", "Mondays \u2013 not"),
        ("On Mondays\u2014not Sundays", "not Sundays", "not Sundays"),
        ("On Mondays\u2014not Sundays", "On Mondays", "On Mondays"),
        ("Dust the lamp.", '"Dust the lamp."', "Dust the lamp."),
    ],
)
def test_other_quotation_marks_and_dashes_are_equal(text: str, quote: str, found: str) -> None:
    assert place(section((text, 1)), quote) == (found, 1)


def test_a_quote_from_a_hidden_paragraph_is_marked() -> None:
    lamps = section(block("Dust the lamp."), block("Sell the lamp.", hidden=True), block("Ends."))

    hidden = {
        q: found.hidden
        for q in ("Dust the", "Sell", "lamp. Sell", "lamp. Ends", "Ends")
        if (found := find_quote(lamps, q))
    }

    assert hidden == {
        "Dust the": False,
        "Sell": True,
        "lamp. Sell": True,
        "lamp. Ends": True,
        "Ends": False,
    }


def test_a_place_that_a_reader_can_see_wins() -> None:
    lamps = section(block("Dust the lamp.", 1, hidden=True), block("Dust the lamp.", 2))
    found = find_quote(lamps, "Dust the lamp.")
    assert found is not None
    assert (found.page, found.hidden) == (2, False)


def test_the_first_of_several_hidden_places_is_taken() -> None:
    lamps = section(*[block("Sell the lamp.", page, hidden=True) for page in (1, 2)])
    assert place(lamps, "Sell the lamp.") == ("Sell the lamp.", 1)


def test_the_visible_places_of_a_quote() -> None:
    lamps = section(
        block("Dust the lamp.", 1),
        block("The lamp.", 2, hidden=True),
        block("the lamps, The Lamp", 3),
    )

    places = visible_places(lamps, "the lamp")

    assert [(lamps.text[found.start : found.end], found.page) for found in places] == [
        ("the lamp", 1),
        ("The Lamp", 3),
    ]
    assert len(visible_places(section(("a " * 100, 1)), "a")) == 20


def test_a_suspect_table_can_be_quoted() -> None:
    found = find_quote(section(block("lamp | red", table=True, hidden=True)), "lamp | red")
    assert found is not None
    assert not found.hidden


def test_a_whole_number_is_found_after_a_part_of_another_one() -> None:
    assert place(section(("After 365 days.", 1), ("After 5 Days.", 2)), "5 days") == (
        "5 Days",
        2,
    )


def test_marks_next_to_a_quote_do_not_matter() -> None:
    assert place(section(('Send "fc_id" (once).', 1)), "fc_id") == ("fc_id", 1)
    assert place(section(("Ends in 5.", 1)), "5.") == ("5.", 1)


def test_a_section_without_text_has_no_quote() -> None:
    assert place(section(), "lamp") is None
