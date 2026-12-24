"""The database side of the retrieval eval, with a few cases and a fake model."""

from collections.abc import Sequence
from typing import Any

import pytest

from grounded_docs.config import DatabaseSettings
from grounded_docs.domain.document import Block, Document, Section
from grounded_docs.evals.retrieval import CONFIGURATIONS, FIRST, RetrievalCase, run_cases
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.retrieval.embedder import QUERY_PREFIX, Vector
from grounded_docs.retrieval.indexing import index_version
from grounded_docs.retrieval.search import search
from grounded_docs.store import repository as repo
from grounded_docs.store.db import Conn, connect
from tests.fakes import FakeEmbedder
from tools.corpus import retrieval_eval
from tools.corpus.questions import QuestionSet, load_questions
from tools.corpus.render import BUILD_DIR, VERSIONS

pytestmark = pytest.mark.integration

# The first questions of the set; a few have gold facts and are not holdout.
QUESTIONS = 4


@pytest.fixture(autouse=True)
def few_questions(monkeypatch: pytest.MonkeyPatch) -> None:
    few = QuestionSet(questions=load_questions().questions[:QUESTIONS])
    monkeypatch.setattr(retrieval_eval, "load_questions", lambda: few)


class FailsOnQuestions(FakeEmbedder):
    """Fails after the documents, chunks and their vectors are stored."""

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        if texts[0].startswith(QUERY_PREFIX):
            raise ConnectionError("the model is down")
        return super().embed(texts)


def contents(conn: Conn) -> list[list[tuple[Any, ...]]]:
    queries = (
        "SELECT version, file_sha256, ctid::text FROM documents ORDER BY version",
        "SELECT id, ctid::text FROM chunks ORDER BY id",
        "SELECT model_id, text_sha256 FROM embedding_cache ORDER BY model_id, text_sha256",
    )
    return [conn.execute(query).fetchall() for query in queries]


def test_every_configuration_runs_and_two_runs_agree(conn: Conn) -> None:
    first = retrieval_eval.run(conn, FakeEmbedder(), BUILD_DIR)

    configurations = {(r.case.version, r.strategy, r.mode) for r in first}
    assert len(configurations) == len(VERSIONS) * 2 * 3
    cases = {(r.case.version, r.case.question_id) for r in first}
    assert len(first) == len(cases) * 2 * 3
    assert all(r.first_ids for r in first if r.mode != "keyword")
    assert retrieval_eval.run(conn, FakeEmbedder(), BUILD_DIR) == first


def test_each_configuration_uses_its_own_complete_ranking(conn: Conn) -> None:
    fake, question = FakeEmbedder(), "Which errors can a request return?"
    repo.save_document(conn, PdfSource(BUILD_DIR / "docs-v1.pdf", "v1").load(), "hash")
    counts = index_version(conn, "v1", fake)
    expected = {}
    for strategy, mode in CONFIGURATIONS:
        found = search(
            conn, fake, question, version="v1", strategy=strategy, mode=mode, k=counts[strategy]
        )
        expected[strategy, mode] = [r.chunk for r in found]
    assert len({tuple(c.id for c in ranked) for ranked in expected.values()}) == 6

    for configuration, ranked in expected.items():
        # The last chunk that is visible and that no chunk above it repeats.
        texts = [" ".join(chunk.text.split()) for chunk in ranked]
        rank = max(
            n
            for n, chunk in enumerate(ranked, 1)
            if not chunk.hidden_suspect and not any(texts[n - 1] in t for t in texts[: n - 1])
        )
        assert rank > len(ranked) - 5
        case = RetrievalCase(
            question_id="Q-901",
            version="v1",
            question=question,
            type="single_hop",
            passages={"F-901": texts[rank - 1]},
            sections=(ranked[rank - 1].section_id.split("/")[0],),
        )
        results = {(r.strategy, r.mode): r for r in run_cases(conn, fake, [case], counts)}
        assert list(results) == list(CONFIGURATIONS)
        assert results[configuration].fact_ranks == {"F-901": rank}
        assert results[configuration].first_ids == tuple(c.id for c in ranked[:FIRST])


@pytest.mark.parametrize("fails", [False, True])
def test_the_database_is_left_as_it_was(test_settings: DatabaseSettings, fails: bool) -> None:
    block = Block(kind="paragraph", text="Stored before.", page=1, hidden_suspect=False)
    section = Section(section_id="alpha", heading_path=("Alpha",), blocks=(block,))
    stored = Document(version="v1", sections=(section,))
    try:
        with connect(test_settings) as setup:
            repo.save_document(setup, stored, "before")
        with connect(test_settings) as reader:
            before = contents(reader)

        with connect(test_settings) as conn:  # commits on exit, unless the run rolls back
            if fails:
                with pytest.raises(ConnectionError):
                    retrieval_eval.run(conn, FailsOnQuestions(), BUILD_DIR)
            else:
                assert retrieval_eval.run(conn, FakeEmbedder(), BUILD_DIR)

        with connect(test_settings) as reader:
            assert contents(reader) == before
            assert repo.load_document(reader, "v1") == stored
    finally:
        with connect(test_settings) as cleanup:
            cleanup.execute("DELETE FROM documents WHERE version = %s", ("v1",))
