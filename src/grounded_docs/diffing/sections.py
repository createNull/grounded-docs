"""Which sections differ between two versions of a documentation set."""

from typing import Literal

from pydantic import BaseModel, ConfigDict

from grounded_docs.domain.document import Document, Section
from grounded_docs.domain.text import visible_text


class SectionChange(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, str_min_length=1)

    section_id: str
    kind: Literal["changed", "removed", "added"]


def normalized(text: str) -> str:
    return " ".join(visible_text(text).split())


def headings(section: Section) -> tuple[str, ...]:
    """Two different ones can give the same section ID, such as "C++" and "C#"."""
    return tuple(map(normalized, section.heading_path))


def _reads_the_same(one: Section, other: Section) -> bool:
    return headings(one) == headings(other) and one.fingerprint == other.fingerprint


def changed_sections(old: Document, new: Document) -> tuple[SectionChange, ...]:
    """Changed and removed sections in the reading order of `old`, then the added ones in that
    of `new`. Sections are the same section if they have the same ID."""
    before = {section.section_id: section for section in old.sections}
    after = {section.section_id: section for section in new.sections}
    changes: list[SectionChange] = []
    for section_id, section in before.items():
        other = after.get(section_id)
        if other is None:
            changes.append(SectionChange(section_id=section_id, kind="removed"))
        elif not _reads_the_same(section, other):
            changes.append(SectionChange(section_id=section_id, kind="changed"))
    changes += [
        SectionChange(section_id=section_id, kind="added")
        for section_id in after
        if section_id not in before
    ]
    return tuple(changes)
