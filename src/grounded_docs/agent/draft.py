"""What the model writes as its answer, and the check that turns it into the parts of an `Answer`.

A problem goes back to the model in a message of the user. So it holds no text of the model or of
a document, or an injection could get into that message.
"""

from collections.abc import Callable
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from grounded_docs.domain.answer import Citation, Claim, Status
from grounded_docs.domain.document import Section
from grounded_docs.domain.text import visible_text
from grounded_docs.llm.base import LLMResponse
from grounded_docs.validate.quotes import find_quote

# A repair message must fit into the context, however wrong the answer is.
MAX_PROBLEMS = 10
_TRUNCATED = "The answer was cut off, because it is too long. Use fewer claims and shorter quotes."

LoadSection = Callable[[str], Section | None]  # by section_id, in the version that was asked about


# No docstrings on these three: they would go into the schema that the model reads.
class _DraftModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class DraftCitation(_DraftModel):
    section_id: str
    quote: str


class DraftClaim(_DraftModel):
    text: str
    citations: list[DraftCitation] = Field(min_length=1)


# The claims come first, so that the model writes them before it decides on the status.
class Draft(_DraftModel):
    claims: list[DraftClaim]
    status: Status
    answer_text: str


@dataclass(frozen=True)
class Checked:
    status: Status
    answer_text: str
    claims: tuple[Claim, ...]
    conflict: tuple[Citation, Citation] | None


def draft_schema() -> dict[str, JsonValue]:
    return Draft.model_json_schema()


def _place(location: tuple[int | str, ...]) -> str:
    """Only our own field names: an unknown key is text of the model."""
    known = {*Draft.model_fields, *DraftClaim.model_fields, *DraftCitation.model_fields}
    place = ""
    for part in location:
        if isinstance(part, int):
            place += f"[{part}]"
        elif part in known:
            place += f".{part}" if place else part
    return place or "the JSON"


def _parse(content: str) -> Draft | list[str]:
    try:
        return Draft.model_validate_json(content)
    except ValidationError as error:
        return [f"{_place(e['loc'])}: {e['msg']}" for e in error.errors()]


def _citation(cited: DraftCitation, place: str, version: str, load: LoadSection) -> Citation | str:
    section_id = visible_text(cited.section_id)
    section = load(section_id)
    if section is None:
        return f"{place}: this documentation version has no section with this section_id."
    found = find_quote(section, visible_text(cited.quote))
    if found is None:
        return f"{place}: this quote is not in this section word for word."
    if found.hidden:
        # Hidden text is a usual place for an injection, and nobody can check such a citation.
        return f"{place}: a reader of the PDF may not see this text, so it is no evidence."
    return Citation(doc_version=version, page=found.page, section_id=section_id, quote=found.text)


def _claim(
    claim: DraftClaim, place: str, version: str, load: LoadSection, problems: list[str]
) -> Claim | None:
    """None, with its problems added to `problems`, if something is wrong."""
    text = visible_text(claim.text)
    citations: list[Citation] = []
    wrong: list[str] = [] if text.strip() else [f"{place}.text: it is blank."]
    for number, cited in enumerate(claim.citations):
        checked = _citation(cited, f"{place}.citations[{number}]", version, load)
        if isinstance(checked, str):
            wrong.append(checked)
        else:
            citations.append(checked)
    problems += wrong
    return None if wrong else Claim(text=text, citations=tuple(citations))


def _count_problems(status: Status, claims: int) -> list[str]:
    if status == "answered" and claims < 1:
        return ['claims: the status "answered" needs at least 1 claim.']
    if status == "conflicting" and claims < 2:
        return ['claims: the status "conflicting" needs at least 2 claims, one for each side.']
    return []


def _overlap(one: Citation, other: Citation) -> bool:
    same_section = one.section_id == other.section_id
    return same_section and (one.quote in other.quote or other.quote in one.quote)


def _checked(draft: Draft, version: str, load: LoadSection) -> Checked | list[str]:
    answer_text = visible_text(draft.answer_text)
    problems = [] if answer_text.strip() else ["answer_text: it is blank."]
    if draft.status == "not_in_docs":
        return problems or Checked(draft.status, answer_text, (), None)
    problems += _count_problems(draft.status, len(draft.claims))
    claims = [
        checked
        for number, claim in enumerate(draft.claims)
        if (checked := _claim(claim, f"claims[{number}]", version, load, problems)) is not None
    ]
    if problems:
        return problems
    conflict = None
    if draft.status == "conflicting":
        conflict = (claims[0].citations[0], claims[1].citations[0])
        if _overlap(*conflict):
            return ["claims[1].citations[0]: the two sides of a conflict need different quotes."]
    return Checked(draft.status, answer_text, tuple(claims), conflict)


def _limited(problems: list[str]) -> list[str]:
    if len(problems) <= MAX_PROBLEMS:
        return problems
    return [*problems[:MAX_PROBLEMS], "There are more problems, which are not listed."]


def check_draft(response: LLMResponse, version: str, load: LoadSection) -> Checked | list[str]:
    """The parts of an `Answer`, or what is wrong with the response."""
    if response.truncated:
        return [_TRUNCATED]
    draft = _parse(response.message.content)
    checked = draft if isinstance(draft, list) else _checked(draft, version, load)
    return _limited(checked) if isinstance(checked, list) else checked
