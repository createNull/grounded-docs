"""The answer to one question, with the passages that support it."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from grounded_docs.domain.usage import Usage

Status = Literal["answered", "not_in_docs", "conflicting"]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True, str_min_length=1)


class Citation(_Strict):
    doc_version: str
    page: int = Field(ge=1)
    section_id: str
    quote: str  # an exact substring of `Section.text`; if validated, whole sentences or table rows


class Claim(_Strict):
    text: str
    citations: tuple[Citation, ...] = Field(min_length=1)


class Validation(_Strict):
    """The check of the claims against the text that they cite."""

    model_id: str
    prompt: str  # the name of the prompt file
    dropped_claims: int = Field(ge=0)


class Answer(_Strict):
    status: Status
    answer_text: str
    claims: tuple[Claim, ...]
    conflict: tuple[Citation, Citation] | None = None  # the two sides that disagree
    validation: Validation | None = None  # None: the validator was off
    prompt_version: str
    model_id: str
    usage: Usage
    trace_id: str

    @model_validator(mode="after")
    def _claims_match_the_status(self) -> Self:
        count = len(self.claims)
        if self.status == "answered" and count < 1:
            raise ValueError("answered needs a claim")
        if self.status == "not_in_docs" and count:
            raise ValueError("not_in_docs has no claims")
        if self.status == "conflicting" and count < 2:
            raise ValueError("conflicting needs 2 claims")
        return self

    @model_validator(mode="after")
    def _conflict_matches_the_status(self) -> Self:
        if (self.conflict is not None) != (self.status == "conflicting"):
            raise ValueError("conflict is for the status conflicting, which needs it")
        if self.conflict is None:
            return self
        if self.conflict[0] == self.conflict[1]:
            raise ValueError("the two sides of a conflict are the same citation")
        cited = [citation for claim in self.claims for citation in claim.citations]
        if any(side not in cited for side in self.conflict):
            raise ValueError("a side of the conflict is not a citation of a claim")
        return self
