from pathlib import Path
from typing import Any

import psycopg
import pytest

from grounded_docs.domain.document import Chunk, Strategy
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.retrieval.chunkers import chunk_fixed, chunk_sections
from grounded_docs.store import repository as repo

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus" / "build"


def test_stored_chunks_load_as_the_chunkers_returned_them(conn: psycopg.Connection[Any]) -> None:
    document = PdfSource(CORPUS / "docs-v1.pdf", "v1").load()
    made: dict[Strategy, list[Chunk]] = {
        "fixed": chunk_fixed(document),
        "section": chunk_sections(document),
    }
    repo.save_document(conn, document, "hash")
    for strategy, chunks in made.items():
        repo.save_chunks(conn, "v1", strategy, chunks)

    for strategy, chunks in made.items():
        assert chunks
        assert repo.load_chunks(conn, "v1", strategy) == chunks
