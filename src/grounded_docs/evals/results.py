"""One line of an eval results file (schemas/eval-results-v1.schema.json)."""

from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from grounded_docs.domain.answer import Citation, Claim, Status

SCHEMA: Literal["grounded-docs.eval-results/v1"] = "grounded-docs.eval-results/v1"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)


class Expected(_Strict):
    status: Status
    values: tuple[str, ...]  # of the gold facts, with their units


class Artifacts(_Strict):
    """For a person who reads the results; no metric is computed from them again."""

    question: str
    expected: Expected
    status: Status | None  # None, like the next ones, for a run that gave no answer
    answer_text: str | None
    claims: tuple[Claim, ...]
    conflict: tuple[Citation, Citation] | None
    dropped_claims: int | None  # also None when the validator was off
    unsupported: tuple[str, ...]  # what `unsupported_claims` counts
    trace_id: str | None
    error: str | None


class EvalRecord(_Strict):
    schema_name: Literal["grounded-docs.eval-results/v1"] = Field(alias="schema")
    run_id: str
    git_sha: str | None = None
    suite: str
    variant: str
    case_id: str
    trial: int = Field(ge=0)
    planned_records: int = Field(ge=1)  # of the whole run, so that one that broke off shows
    started_at: AwareDatetime
    metrics: dict[str, bool | int | None]
    tags: dict[str, str]
    artifacts: Artifacts


def to_line(record: EvalRecord) -> str:
    """The schema wants a text for `git_sha` if it is there, and null metrics must stay."""
    exclude = {"git_sha"} if record.git_sha is None else None
    return record.model_dump_json(by_alias=True, exclude=exclude) + "\n"


def read_records(text: str) -> list[EvalRecord]:
    """The records of a results file. Raises `ValueError` if a line is not one."""
    # Not splitlines(): a quote can hold a line separator that JSON leaves as it is.
    records = []
    for number, line in enumerate(text.split("\n"), 1):
        try:
            records += [EvalRecord.model_validate_json(line)] if line else []
        except ValueError as error:
            raise ValueError(f"line {number} is no record: {error}") from None
    return records
