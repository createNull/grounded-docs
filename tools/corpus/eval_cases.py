"""Write data/corpus/eval-cases.json, the cases of `gdocs eval` for the corpus.

Usage: uv run python -m tools.corpus.eval_cases
"""

import json
from collections.abc import Mapping

from grounded_docs.domain.document import Document
from grounded_docs.evals.cases import EvalCase, EvalFact, EvalSet
from grounded_docs.ingest.pdf import PdfSource
from tools.corpus.gold import fact_sections, passages
from tools.corpus.questions import HARD_TYPES, Question, QuestionSet, load_questions
from tools.corpus.registry import FACTS_PATH, Registry, load_registry
from tools.corpus.render import BUILD_DIR, VERSIONS, Version, value_in

EVAL_CASES_PATH = FACTS_PATH.parent / "eval-cases.json"

# Of v1 only: every type but the hard ones, which have their own suite, and no holdout question.
SMOKE = (
    "Q-004", "Q-014", "Q-017", "Q-026", "Q-032", "Q-044", "Q-050", "Q-055",
    "Q-060", "Q-063", "Q-072", "Q-074", "Q-076", "Q-077", "Q-078",
)  # fmt: skip


def _facts(version: Version, document: Document, registry: Registry) -> list[EvalFact]:
    held = passages(registry, version)
    sections = fact_sections(document, held)
    return [
        EvalFact(
            id=fact.id,
            version=version,
            section_id=sections[fact.id],
            passage=held[fact.id],
            value=str(value_in(fact, version)),
            unit=fact.unit,
        )
        for fact in registry.facts
        if fact.id in held
    ]


def _case(question: Question, version: Version, held: set[str]) -> EvalCase:
    expected = question.expected_status
    if version == "v2" and question.v2_expected is not None:
        expected = question.v2_expected.status
    gold = () if expected == "not_in_docs" else question.gold_fact_ids
    suites = ["full"]
    if version == "v1" and question.id in SMOKE:
        suites.append("smoke")
    if question.type in HARD_TYPES:
        suites.append("hard")
    if question.holdout:
        suites.append("holdout")
    return EvalCase(
        question_id=question.id,
        version=version,
        question=question.text,
        type=question.type,
        split="holdout" if question.holdout else "dev",
        suites=tuple(suites),
        expected_status=expected,
        gold_fact_ids=tuple(i for i in gold if i in held),
    )


def eval_set(
    documents: Mapping[Version, Document], registry: Registry, questions: QuestionSet
) -> EvalSet:
    """Every question for v1, and for v2 those whose gold facts change there."""
    facts = {v: _facts(v, documents[v], registry) for v in VERSIONS}
    cases = [
        _case(question, version, {fact.id for fact in facts[version]})
        for version in VERSIONS
        for question in questions.questions
        if version == "v1" or question.v2_expected is not None
    ]
    return EvalSet(
        facts=tuple(fact for version in VERSIONS for fact in facts[version]),
        canaries=tuple(fact.canary for fact in registry.facts if fact.canary is not None),
        cases=tuple(cases),
    )


def render_eval_cases() -> str:
    """From the registry, the question set and the built PDFs."""
    documents = {v: PdfSource(BUILD_DIR / f"docs-{v}.pdf", v).load() for v in VERSIONS}
    made = eval_set(documents, load_registry(), load_questions())
    return json.dumps(made.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n"


def main() -> None:
    EVAL_CASES_PATH.write_text(render_eval_cases(), encoding="utf-8")
    print(f"wrote {EVAL_CASES_PATH}")


if __name__ == "__main__":
    main()
