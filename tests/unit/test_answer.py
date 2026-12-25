from typing import Any

import pytest
from pydantic import ValidationError

from grounded_docs.domain.answer import Answer, Citation, Claim, Validation
from grounded_docs.domain.usage import Usage


def citation(quote: str = "Water the ferns.", page: int = 1) -> Citation:
    return Citation(doc_version="v1", page=page, section_id="garden", quote=quote)


def claim(*citations: Citation) -> Claim:
    return Claim(text="A claim.", citations=citations or (citation(),))


def answer(**changes: Any) -> Answer:
    fields: dict[str, Any] = {
        "status": "answered",
        "answer_text": "Water them.",
        "claims": (claim(),),
        "prompt_version": "v1",
        "model_id": "fake-model",
        "usage": Usage(input_tokens=1, output_tokens=1, latency_ms=1),
        "trace_id": "abc",
    }
    return Answer(**(fields | changes))


ONE, TWO = citation("One."), citation("Two.")
CONFLICT: dict[str, Any] = {
    "status": "conflicting",
    "claims": (claim(ONE), claim(TWO)),
    "conflict": (ONE, TWO),
}


@pytest.mark.parametrize(
    "changes", [{}, {"status": "not_in_docs", "claims": ()}, CONFLICT], ids=str
)
def test_a_valid_answer_survives_json(changes: dict[str, Any]) -> None:
    made = answer(**changes)
    assert Answer.model_validate_json(made.model_dump_json()) == made


@pytest.mark.parametrize(
    "changes",
    [
        {"claims": ()},
        {"status": "not_in_docs"},
        CONFLICT | {"claims": (claim(ONE, TWO),)},
        CONFLICT | {"conflict": None},
        {"claims": (claim(ONE), claim(TWO)), "conflict": (ONE, TWO)},
        CONFLICT | {"conflict": (ONE, ONE)},
        CONFLICT | {"conflict": (ONE, citation("Three."))},
        {"answer_text": ""},
        {"extra": 1},
    ],
)
def test_an_inconsistent_answer_is_refused(changes: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        answer(**changes)


@pytest.mark.parametrize(
    "fields",
    [
        {"page": 0},
        {"quote": ""},
        {"section_id": ""},
    ],
)
def test_a_citation_needs_a_place_and_a_quote(fields: dict[str, Any]) -> None:
    good: dict[str, Any] = {"doc_version": "v1", "page": 1, "section_id": "a", "quote": "q"}
    with pytest.raises(ValidationError):
        Citation(**(good | fields))


def test_a_claim_needs_a_citation() -> None:
    with pytest.raises(ValidationError):
        Claim(text="A claim.", citations=())


def test_the_validation_of_an_answer() -> None:
    assert answer().validation is None
    made = answer(validation=Validation(model_id="small", prompt="p.md", dropped_claims=0))
    assert Answer.model_validate_json(made.model_dump_json()) == made
    with pytest.raises(ValidationError):
        Validation(model_id="small", prompt="p.md", dropped_claims=-1)
