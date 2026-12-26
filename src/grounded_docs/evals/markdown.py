"""The parts of markdown that the eval reports share."""

import re
from collections.abc import Sequence

from grounded_docs.domain.text import visible_text


def safe(text: str) -> str:
    """Text of documents and models as data: one line, without a table border, a link with a text
    of its own, an image or HTML."""
    return re.sub(r"([\\`|<\[\]])", r"\\\1", " ".join(visible_text(text).split()))


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return [f"| {' | '.join(cells)} |" for cells in lines]
