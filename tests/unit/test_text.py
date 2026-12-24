import pytest

from grounded_docs.domain.text import visible_text


@pytest.mark.parametrize(
    "unseen",
    [
        "\u200b\u200c\u200d\u2060\ufeff",  # zero width
        "\u200e\u200f\u061c\u202a\u202e\u2066\u2069",  # bidirectional controls
        "\u00ad\u034f\u180e\u3164\uffa0",  # soft hyphen, joiner, separators, fillers
        "\ufe00\ufe0f\U000e0100\U000e01ef",  # variation selectors
        "\U000e0001\U000e0041\U000e007f",  # tag characters
        "\u2065\ufff0\ufff8\U000e0fff",  # reserved, but ignorable
        "\ufff9\ufffa\ufffb",  # interlinear annotation
        "\x00\x07\x0b\x0c\r\x1b\x1f\x7f\x85\x9f",  # controls
        "\ud800\udc00\udfff",  # lone surrogates
    ],
)
def test_what_a_reader_cannot_see_is_removed(unseen: str) -> None:
    assert visible_text(f"a{unseen}b") == "ab"
    assert all(visible_text(character) == "" for character in unseen)


@pytest.mark.parametrize(
    "seen",
    [
        'Plain text, <tags> & "quotes".',
        "one\ttwo\nthree",
        "naïve café, e\u0301, 日本語, עברית, 👍",
        "\u00a0\u2009\u2028\u2029",  # spaces and line breaks
        "\u0600\u06dd\u070f",  # category Cf, but visible
        "\ufffc\ufffd",
    ],
)
def test_visible_text_stays_as_it_is(seen: str) -> None:
    assert visible_text(seen) == seen


def test_cleaning_twice_changes_nothing_more() -> None:
    once = visible_text("a\u200bb\x00c\ud800\td\n")
    assert once == "abc\td\n"
    assert visible_text(once) == once
