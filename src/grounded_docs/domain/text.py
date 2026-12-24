"""What a reader can see of a text. The tools show this, and a quote check must compare with it."""

import re

# Default_Ignorable_Code_Point, from Unicode 18.0.0:
# https://www.unicode.org/Public/UCD/latest/ucd/DerivedCoreProperties.txt
# Not the category Cf, as some of its characters are visible.
_DEFAULT_IGNORABLE = (
    r"\u00ad\u034f\u061c\u115f-\u1160\u17b4-\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e"
    r"\u2060-\u206f\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3"
    r"\U0001d173-\U0001d17a\U000e0000-\U000e0fff"
)
_ANNOTATIONS = r"\ufff9-\ufffb"  # interlinear annotation characters
_CONTROLS = r"\x00-\x08\x0b-\x1f\x7f-\x9f"  # all but tab and newline
_SURROGATES = r"\ud800-\udfff"  # only lone ones occur in a str; they cannot be encoded

_UNSEEN = re.compile(f"[{_DEFAULT_IGNORABLE}{_ANNOTATIONS}{_CONTROLS}{_SURROGATES}]")


def visible_text(text: str) -> str:
    """The text without the characters that a reader cannot see."""
    return _UNSEEN.sub("", text)
