"""What the model writes as its answer, and the check that turns it into the parts of an `Answer`.

With a claim check, only the claims that pass it go into the answer, and the text of the answer is
made from them.

A problem goes back to the model in a message of the user. So it holds no text of the model or of
a document, or an injection could get into that message.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue, ValidationError

from grounded_docs.domain.answer import Citation, Claim, Status
from grounded_docs.domain.document import Section
from grounded_docs.domain.text import visible_text
from grounded_docs.llm.base import LLMResponse
from grounded_docs.validate.evidence import Evidence, evidence_for
from grounded_docs.validate.quotes import find_quote, visible_places

# A repair message must fit into the context, however wrong the answer is.
MAX_PROBLEMS = 10
_TRUNCATED = "The answer was cut off, because it is too long. Use fewer claims and shorter quotes."
_SAME_QUOTES = "claims[1].citations[0]: the two sides of a conflict need different quotes."
_NO_CONFLICT = "claims[1]: its quote says the same as claims[0], so this is no conflict."
_REPEATED = "this quote stands in more than one place. Quote the whole sentence or table row."
_CONFLICTING = "The documentation gives conflicting answers:"
_OPEN_CONFLICT = "The documentation may give conflicting answers. Only this could be confirmed:"
_NOT_IN_DOCS = "The documentation does not answer this question."
_NOT_CONFIRMED = "No answer could be confirmed by the documentation."

LoadSection = Callable[[str], Section | None]  # by section_id, in the version that was asked about
# "claim": whether its own evidence supports a claim. "conflict": whether the evidence of the other
# side of a conflict supports it too. Then the two sides agree.
Purpose = Literal["claim", "conflict"]
# The problem of a claim with some evidence, or None.
CheckClaim = Callable[[Purpose, str, Sequence[Evidence]], str | None]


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
    dropped_claims: int = 0
    open_conflict: bool = False  # the model reported one, and it is neither confirmed nor refuted


@dataclass(frozen=True)
class Review:
    problems: list[str]  # empty if nothing has to be repaired
    checked: Checked | None  # None if the response gives no answer


@dataclass(frozen=True)
class _Source:
    citation: Citation
    evidence: Evidence
    section: Section

    def is_repeated(self, quote: str) -> bool:
        """Whether the quote also stands where it has another evidence."""
        places = visible_places(self.section, quote)
        return any(evidence_for(self.section, place) != self.evidence for place in places)


@dataclass(frozen=True)
class _Cited:
    claim: Claim
    evidence: tuple[Evidence, ...]  # one for each citation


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


def _citation(cited: DraftCitation, place: str, version: str, load: LoadSection) -> _Source | str:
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
    quote = section.text[found.start : found.end]
    return _Source(
        citation=Citation(doc_version=version, page=found.page, section_id=section_id, quote=quote),
        evidence=evidence_for(section, found),
        section=section,
    )


def _claim(
    claim: DraftClaim,
    place: str,
    version: str,
    load: LoadSection,
    check_claim: CheckClaim | None,
    problems: list[str],
) -> _Cited | None:
    """None, with its problems added to `problems`, if something is wrong."""
    text = visible_text(claim.text)
    sources: list[_Source] = []
    wrong: list[str] = [] if text.strip() else [f"{place}.text: it is blank."]
    for number, quoted in enumerate(claim.citations):
        checked = _citation(quoted, f"{place}.citations[{number}]", version, load)
        if isinstance(checked, str):
            wrong.append(checked)
        else:
            sources.append(checked)
    evidence = tuple(source.evidence for source in sources)
    citations = tuple(source.citation for source in sources)
    if check_claim is not None:
        # The reader sees what was checked.
        citations = tuple(
            source.citation.model_copy(update={"quote": source.evidence.text}) for source in sources
        )
        if not wrong and (problem := check_claim("claim", text, evidence)) is not None:
            wrong = [
                f"{place}.citations[{number}]: {_REPEATED}"
                for number, source in enumerate(sources)
                if source.is_repeated(source.citation.quote)
            ] or [f"{place}.text: {problem}"]
    problems += wrong
    return None if wrong else _Cited(Claim(text=text, citations=citations), evidence)


def _claims(
    draft: Draft,
    version: str,
    load: LoadSection,
    check_claim: CheckClaim | None,
    problems: list[str],
) -> list[_Cited | None]:
    """In the order of the draft, with None for each claim that is not good."""
    return [
        _claim(claim, f"claims[{number}]", version, load, check_claim, problems)
        for number, claim in enumerate(draft.claims)
    ]


def _count_problems(status: Status, claims: int) -> list[str]:
    if status == "answered" and claims < 1:
        return ['claims: the status "answered" needs at least 1 claim.']
    if status == "conflicting" and claims < 2:
        return ['claims: the status "conflicting" needs at least 2 claims, one for each side.']
    return []


def _overlap(one: Citation, other: Citation) -> bool:
    same_section = one.section_id == other.section_id
    return same_section and (one.quote in other.quote or other.quote in one.quote)


def _as_written(draft: Draft, version: str, load: LoadSection) -> Review:
    """Without a claim check: the answer of the model as it is, or nothing."""
    answer_text = visible_text(draft.answer_text)
    problems = [] if answer_text.strip() else ["answer_text: it is blank."]
    claims: tuple[Claim, ...] = ()
    conflict = None
    if draft.status != "not_in_docs":
        problems += _count_problems(draft.status, len(draft.claims))
        cited = _claims(draft, version, load, None, problems)
        claims = tuple(one.claim for one in cited if one is not None)
    if not problems and draft.status == "conflicting":
        conflict = (claims[0].citations[0], claims[1].citations[0])
        if _overlap(*conflict):
            problems = [_SAME_QUOTES]
    if problems:
        return Review(problems, None)
    return Review([], Checked(draft.status, answer_text, claims, conflict))


def _conflict(
    first: _Cited, second: _Cited, check_claim: CheckClaim, problems: list[str]
) -> tuple[Citation, Citation] | None:
    """The two sides, if they disagree."""
    sides = (first.claim.citations[0], second.claim.citations[0])
    if sides[0] == sides[1]:
        problems.append(_SAME_QUOTES)
    elif check_claim("conflict", first.claim.text, second.evidence[:1]) is None:
        problems.append(_NO_CONFLICT)
    else:
        return sides
    return None


def _lines(claims: Sequence[Claim], *first: str) -> str:
    return "\n".join([*first, *(" ".join(claim.text.split()) for claim in claims)])


def _confirmed(draft: Draft, version: str, load: LoadSection, check_claim: CheckClaim) -> Review:
    """With a claim check: an answer of the good claims, and what is wrong with the others."""
    if draft.status == "not_in_docs":
        return Review([], Checked(draft.status, _NOT_IN_DOCS, (), None))
    problems = _count_problems(draft.status, len(draft.claims))
    cited = _claims(draft, version, load, check_claim, problems)
    claims = tuple(one.claim for one in cited if one is not None)
    dropped = len(cited) - len(claims)
    # Refuted only if there were two sides and nothing else, and they say the same.
    is_open = draft.status == "conflicting" and (len(cited) != 2 or None in cited)
    if not claims:
        checked = Checked("not_in_docs", _NOT_CONFIRMED, (), None, dropped, is_open)
        return Review(problems, checked)
    if draft.status != "conflicting":
        return Review(problems, Checked("answered", _lines(claims), claims, None, dropped))
    sides = [side for side in cited[:2] if side is not None]
    conflict = _conflict(sides[0], sides[1], check_claim, problems) if len(sides) == 2 else None
    if conflict is not None:
        text = _lines(claims, _CONFLICTING)
        return Review(problems, Checked("conflicting", text, claims, conflict, dropped))
    text = _lines(claims, _OPEN_CONFLICT)
    return Review(problems, Checked("answered", text, claims, None, dropped, is_open))


def _confirms(checked: Checked) -> int:
    return 2 if checked.conflict else 1 if checked.claims else 0


def after_repair(first: Checked | None, second: Checked | None) -> Checked | None:
    """The repair, unless it takes away a confirmed conflict, the only confirmed claims, or the
    fact that claims were dropped. An open conflict of any of the two stays visible."""
    if first is None or second is None:
        return first or second
    best = second if second.claims and _confirms(second) >= _confirms(first) else first
    if best.status == "answered" and (first.open_conflict or second.open_conflict):
        return replace(best, answer_text=_lines(best.claims, _OPEN_CONFLICT))
    return best


def limited(problems: list[str]) -> list[str]:
    """What goes into a message."""
    if len(problems) <= MAX_PROBLEMS:
        return problems
    return [*problems[:MAX_PROBLEMS], "There are more problems, which are not listed."]


def check_draft(
    response: LLMResponse, version: str, load: LoadSection, check_claim: CheckClaim | None
) -> Review:
    """The parts of an `Answer`, and what is wrong with the response. `check_claim` is None when
    the validator is off."""
    if response.truncated:
        return Review([_TRUNCATED], None)
    draft = _parse(response.message.content)
    if isinstance(draft, list):
        return Review(draft, None)
    if check_claim is None:
        return _as_written(draft, version, load)
    return _confirmed(draft, version, load, check_claim)
