"""The retrieval eval on the corpus: six configurations, the tuning questions, v1 and v2.

Usage: make eval-retrieval   (needs `make up`, `make migrate` and Ollama with the embedding model)
"""

import hashlib
import json
import subprocess
from collections.abc import Sequence
from datetime import date, datetime
from pathlib import Path

from grounded_docs.config import DatabaseSettings
from grounded_docs.evals.retrieval import (
    CaseResult,
    in_report_order,
    record,
    report,
    run_cases,
)
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.llm.adapters.ollama import OllamaEmbedder
from grounded_docs.retrieval.embedder import MODEL_ID, Embedder
from grounded_docs.retrieval.indexing import index_version
from grounded_docs.store.db import Conn, connect
from grounded_docs.store.repository import save_document
from tools.corpus.gold import retrieval_cases
from tools.corpus.questions import load_questions
from tools.corpus.registry import load_registry
from tools.corpus.render import BUILD_DIR, REPO_ROOT, VERSIONS

REPORTS_DIR = REPO_ROOT / "eval" / "reports"


def run(conn: Conn, embedder: Embedder, build_dir: Path) -> list[CaseResult]:
    """Store and index both PDFs, run every case in every configuration, and roll it all back.

    All of it is one transaction that is always rolled back, also on an error. So the eval measures
    the current code and the PDFs of `build_dir`, not whatever is stored, and leaves the database
    as it was. Vectors that are in the cache already are reused; new ones are not kept.
    """
    registry, questions = load_registry(), load_questions()
    results: list[CaseResult] = []
    with conn.transaction(force_rollback=True):
        for version in VERSIONS:
            path = build_dir / f"docs-{version}.pdf"
            document = PdfSource(path, version).load()
            save_document(conn, document, hashlib.sha256(path.read_bytes()).hexdigest())
            counts = index_version(conn, version, embedder)
            cases = retrieval_cases(version, document, registry, questions)
            results += run_cases(conn, embedder, cases, counts)
    return results


def write_reports(
    results: Sequence[CaseResult],
    out_dir: Path,
    *,
    day: str,
    sha: str,
    started_at: str,
    model: str,
) -> tuple[Path, Path]:
    """The markdown report and the JSONL records; returns their paths."""
    run_id = f"retrieval-{day}-{sha}"
    markdown = out_dir / f"{run_id}.md"
    jsonl = out_dir / f"{run_id}.jsonl"
    records = (
        record(result, run_id=run_id, git_sha=sha, started_at=started_at, model=model)
        for result in in_report_order(results)
    )
    lines = [
        json.dumps(made, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
        for made in records
    ]
    out_dir.mkdir(parents=True, exist_ok=True)
    markdown.write_text(report(results, run_id=run_id, git_sha=sha, model=model), encoding="utf-8")
    jsonl.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    return markdown, jsonl


def _git_sha() -> str:
    """The short commit, with `-dirty` for uncommitted changes; `--exclude` keeps tags out."""
    command = ["git", "describe", "--always", "--dirty", "--exclude", "*"]
    done = subprocess.run(command, cwd=REPO_ROOT, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def main() -> None:
    sha = _git_sha()
    started_at = datetime.now().astimezone().isoformat(timespec="seconds")
    with connect(DatabaseSettings()) as conn:
        results = run(conn, OllamaEmbedder(MODEL_ID), BUILD_DIR)
    paths = write_reports(
        results,
        REPORTS_DIR,
        day=date.today().isoformat(),
        sha=sha,
        started_at=started_at,
        model=MODEL_ID,
    )
    for path in paths:
        print(path)


if __name__ == "__main__":
    main()
