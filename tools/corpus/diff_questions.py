"""Write data/corpus/diff-questions.json, the questions of `gdocs diff` for the corpus.

Usage: uv run python -m tools.corpus.diff_questions
"""

import json

from grounded_docs.ingest.pdf import PdfSource
from tools.corpus.gold import diff_questions
from tools.corpus.questions import load_questions
from tools.corpus.registry import FACTS_PATH, load_registry
from tools.corpus.render import BUILD_DIR, VERSIONS

DIFF_QUESTIONS_PATH = FACTS_PATH.parent / "diff-questions.json"


def render_diff_questions() -> str:
    """From the registry, the question set and the built PDFs."""
    documents = {v: PdfSource(BUILD_DIR / f"docs-{v}.pdf", v).load() for v in VERSIONS}
    made = diff_questions(documents, load_registry(), load_questions())
    entries = [question.model_dump(mode="json") for question in made]
    return json.dumps(entries, ensure_ascii=False, indent=2) + "\n"


def main() -> None:
    DIFF_QUESTIONS_PATH.write_text(render_diff_questions(), encoding="utf-8")
    print(f"wrote {DIFF_QUESTIONS_PATH}")


if __name__ == "__main__":
    main()
