from collections.abc import Sequence

import pytest

from grounded_docs.config import DatabaseSettings
from grounded_docs.retrieval.embedder import (
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    CachedEmbedder,
    Vector,
)
from grounded_docs.store import repository as repo
from grounded_docs.store.db import Conn, connect
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.integration


def test_second_call_embeds_nothing_and_gives_equal_vectors(conn: Conn) -> None:
    first = CachedEmbedder(conn, FakeEmbedder()).documents(["one two three", "four"])
    again = FakeEmbedder()

    assert CachedEmbedder(conn, again).documents(["one two three", "four"]) == first
    assert again.calls == 0


def test_only_missing_texts_are_sent_each_once_and_returned_in_place(conn: Conn) -> None:
    CachedEmbedder(conn, FakeEmbedder()).documents(["old"])
    fake = FakeEmbedder()

    vectors = CachedEmbedder(conn, fake).documents(["new", "old", "new", "other"])

    assert fake.calls == 1
    assert fake.texts == [DOCUMENT_PREFIX + "new", DOCUMENT_PREFIX + "other"]
    assert len(vectors) == 4
    assert vectors[0] == vectors[2]
    assert vectors[0] != vectors[1] != vectors[3]
    assert CachedEmbedder(conn, FakeEmbedder()).documents(["old"]) == [vectors[1]]


def test_a_query_and_a_document_do_not_share_an_entry(conn: Conn) -> None:
    fake = FakeEmbedder()
    cached = CachedEmbedder(conn, fake)

    [document] = cached.documents(["same words"])
    query = cached.query("same words")

    assert fake.texts == [DOCUMENT_PREFIX + "same words", QUERY_PREFIX + "same words"]
    assert query != document
    assert cached.query("same words") == query
    assert fake.calls == 2


def test_models_do_not_share_entries(conn: Conn) -> None:
    CachedEmbedder(conn, FakeEmbedder("model-a")).documents(["text"])
    other = FakeEmbedder("model-b")
    CachedEmbedder(conn, other).documents(["text"])
    assert other.calls == 1


def test_a_missing_vector_is_an_error(conn: Conn) -> None:
    class Short(FakeEmbedder):
        def embed(self, texts: Sequence[str]) -> list[Vector]:
            return super().embed(texts)[:-1]

    with pytest.raises(ValueError, match="shorter"):
        CachedEmbedder(conn, Short()).documents(["one", "two"])


def test_no_text_makes_no_call(conn: Conn) -> None:
    fake = FakeEmbedder()
    assert CachedEmbedder(conn, fake).documents([]) == []
    assert fake.calls == 0


def test_nothing_is_committed_for_the_caller(test_settings: DatabaseSettings) -> None:
    with connect(test_settings) as fresh:
        CachedEmbedder(fresh, FakeEmbedder("uncommitted")).documents(["text"])
        fresh.rollback()
        cached = repo.load_cached_embeddings(fresh, "uncommitted", [DOCUMENT_PREFIX + "text"])
        assert cached == {}
