import math
from collections.abc import Collection, Mapping
from pathlib import Path

import pytest

from grounded_docs.config import DatabaseSettings
from grounded_docs.domain.document import (
    Block,
    Chunk,
    Document,
    ScoredChunk,
    SearchMode,
    Section,
    Strategy,
)
from grounded_docs.ingest.pdf import PdfSource
from grounded_docs.retrieval.embedder import DOCUMENT_PREFIX, QUERY_PREFIX, CachedEmbedder
from grounded_docs.retrieval.indexing import index_version
from grounded_docs.retrieval.search import RRF_CONSTANT, NotIndexedError, fuse, search
from grounded_docs.store import repository as repo
from grounded_docs.store.db import Conn, connect
from tests.fakes import FakeEmbedder

pytestmark = pytest.mark.integration

CORPUS = Path(__file__).resolve().parents[2] / "data" / "corpus" / "build"
MODES: tuple[SearchMode, ...] = ("vector", "keyword", "hybrid")
STRATEGIES: tuple[Strategy, ...] = ("fixed", "section")


def store(
    conn: Conn,
    texts: Mapping[str, str],
    *,
    version: str = "v1",
    strategy: Strategy = "fixed",
    hidden: Collection[str] = (),
    model: str = "fake",
) -> None:
    """Chunks by ID, with their embeddings, in a version that has one section."""
    if repo.load_document(conn, version) is None:
        block = Block(kind="paragraph", text="Text.", page=1, hidden_suspect=False)
        section = Section(section_id="alpha", heading_path=("Alpha",), blocks=(block,))
        repo.save_document(conn, Document(version=version, sections=(section,)), "hash")
    chunks = [
        Chunk(
            id=chunk_id,
            doc_version=version,
            section_id="alpha",
            heading_path=("Alpha",),
            page_start=1,
            page_end=1,
            strategy=strategy,
            text=text,
            hidden_suspect=chunk_id in hidden,
        )
        for chunk_id, text in texts.items()
    ]
    repo.save_chunks(conn, version, strategy, chunks)
    vectors = CachedEmbedder(conn, FakeEmbedder(model)).documents(list(texts.values()))
    repo.save_chunk_embeddings(conn, model, dict(zip(texts, vectors, strict=True)))


def find(
    conn: Conn,
    query: str,
    mode: SearchMode,
    *,
    version: str = "v1",
    strategy: Strategy = "fixed",
    k: int = 10,
    include_hidden: bool = True,
    rrf_constant: int = RRF_CONSTANT,
) -> list[ScoredChunk]:
    return search(
        conn,
        FakeEmbedder(),
        query,
        version=version,
        strategy=strategy,
        mode=mode,
        k=k,
        include_hidden=include_hidden,
        rrf_constant=rrf_constant,
    )


def ids(found: list[ScoredChunk]) -> list[str]:
    return [result.chunk.id for result in found]


def cosine(query: str, text: str) -> float:
    first, second = FakeEmbedder().embed([QUERY_PREFIX + query, DOCUMENT_PREFIX + text])
    return math.sumprod(first, second)  # both have length 1


def test_vector_ranks_by_cosine_similarity(conn: Conn) -> None:
    texts = {"a": "pears", "b": "green apples", "c": "green apples and ripe pears"}
    store(conn, texts)

    found = find(conn, "green apples", "vector")

    assert ids(found) == ["b", "c", "a"]
    assert [r.score for r in found] == pytest.approx(
        [cosine("green apples", texts[i]) for i in ids(found)], abs=1e-6
    )
    assert found[0].chunk == repo.load_chunks(conn, "v1", "fixed")[1]


def test_keyword_needs_any_word_and_ranks_more_words_higher(conn: Conn) -> None:
    store(conn, {"a": "A walrus sleeps.", "b": "A walrus met an otter.", "c": "Nothing here."})

    found = find(conn, "Where do the walrus and the otter live?", "keyword")

    assert ids(found) == ["b", "a"]
    assert found[0].score > found[1].score > 0


def test_keyword_prefers_two_words_to_one_repeated(conn: Conn) -> None:
    store(conn, {"a": "walrus walrus walrus", "b": "walrus otter"})
    assert ids(find(conn, "walrus otter", "keyword")) == ["b", "a"]


def test_keyword_matches_a_stem(conn: Conn) -> None:
    store(conn, {"a": "The client is retrying.", "b": "The client stops."})
    assert ids(find(conn, "retries", "keyword")) == ["a"]


@pytest.mark.parametrize("query", ["the of and", "?! & |", ""])
def test_keyword_without_a_word_gives_nothing(conn: Conn, query: str) -> None:
    store(conn, {"a": "The end of the road."})
    assert find(conn, query, "keyword") == []


@pytest.mark.parametrize(
    "query",
    [
        "it's \"quoted\" and 'single'",
        "back\\slash \\' \\",
        "a & b | !c :* <-> (d)",
        "' & ' ') | ('",
        "walrus:* & !otter",
        "http://h.com/a' & 'b?x=\\&y=(2)",
    ],
)
@pytest.mark.parametrize("mode", MODES)
def test_no_query_text_is_an_operator(conn: Conn, query: str, mode: SearchMode) -> None:
    store(conn, {"a": "walrus otter"})
    find(conn, query, mode)


def test_a_negation_in_a_query_excludes_nothing(conn: Conn) -> None:
    store(conn, {"a": "walrus otter"})
    assert ids(find(conn, "walrus & !otter", "keyword")) == ["a"]


def test_a_url_with_an_ampersand_stays_whole(conn: Conn) -> None:
    url = "http://h.com/a?x=1&y=2"
    # Only the whole URL and its path set "b" apart from "a", which has the host alone.
    store(conn, {"a": "Open h.com today.", "b": f"Open {url} today."})

    found = find(conn, url, "keyword")

    assert ids(found) == ["b", "a"]
    assert found[0].score > found[1].score


def test_hybrid_fuses_both_complete_rankings(conn: Conn) -> None:
    store(
        conn,
        {
            "a": "green apples",
            "b": "apples apples apples in a very long list of fruit, nuts, seeds and roots",
            "c": "ripe pears",
            "d": "green hills",
        },
    )
    by_vector, by_words = find(conn, "apples", "vector"), find(conn, "apples", "keyword")
    expected = fuse([ids(by_vector), ids(by_words)])

    found = find(conn, "apples", "hybrid")

    assert ids(found) == list(expected)
    assert [r.score for r in found] == [expected[i] for i in ids(found)]
    assert ids(find(conn, "apples", "hybrid", k=2)) == list(expected)[:2]


def test_hybrid_fuses_before_it_cuts(conn: Conn) -> None:
    # "the" is a word for the fake model and a stop word for the keyword search.
    many = " ".join(f"word{n}" for n in range(40))
    texts = {"a": "the the the", "b": "kappa", "c": "the one two", "d": f"kappa kappa kappa {many}"}
    store(conn, texts)
    assert ids(find(conn, "the kappa", "vector")) == ["a", "b", "c", "d"]
    assert ids(find(conn, "the kappa", "keyword")) == ["d", "b"]

    # The second of both rankings wins, although neither has it in its first k.
    [best] = find(conn, "the kappa", "hybrid", k=1)
    assert best.chunk.id == "b"
    assert best.score == pytest.approx(1 / 62 + 1 / 62)

    [best] = find(conn, "the kappa", "hybrid", k=1, rrf_constant=1)
    assert best.chunk.id == "d"
    assert best.score == pytest.approx(1 / 5 + 1 / 2)


def test_hybrid_tie_goes_to_the_vector_ranking(conn: Conn) -> None:
    store(conn, {"a": "kappa kappa one two three four five six seven", "z": "kappa"})
    assert ids(find(conn, "kappa", "vector")) == ["z", "a"]
    assert ids(find(conn, "kappa", "keyword")) == ["a", "z"]

    found = find(conn, "kappa", "hybrid")

    assert ids(found) == ["z", "a"]
    assert found[0].score == found[1].score


@pytest.mark.parametrize("mode", MODES)
def test_only_the_asked_version_strategy_and_model(conn: Conn, mode: SearchMode) -> None:
    store(conn, {"wanted": "walrus"})
    store(conn, {"other-version": "walrus"}, version="v2")
    store(conn, {"other-strategy": "walrus"}, strategy="section")

    assert ids(find(conn, "walrus", mode)) == ["wanted"]
    assert ids(find(conn, "walrus", mode, strategy="section")) == ["other-strategy"]
    assert ids(find(conn, "walrus", mode, version="v2")) == ["other-version"]


def test_vectors_of_another_model_are_not_compared(conn: Conn) -> None:
    store(conn, {"wanted": "walrus", "foreign": "walrus walrus"})
    vector = CachedEmbedder(conn, FakeEmbedder("other")).documents(["walrus"])[0]
    repo.save_chunk_embeddings(conn, "other", {"foreign": vector})

    assert ids(find(conn, "walrus", "vector")) == ["wanted"]
    # The words of a chunk do not depend on the model that embedded it.
    assert sorted(ids(find(conn, "walrus", "hybrid"))) == ["foreign", "wanted"]


@pytest.mark.parametrize("mode", MODES)
def test_hidden_chunks_are_labeled_or_left_out_before_the_cut(conn: Conn, mode: SearchMode) -> None:
    texts = {
        "h1": "walrus",
        "h2": "walrus walrus",
        "v1": "walrus on the ice",
        "v2": "walrus in the sea near the old harbor wall",
        "v3": "walrus by a boat full of nets and ropes and crates",
    }
    store(conn, texts, hidden={"h1", "h2"})

    everything = find(conn, "walrus", mode)
    visible = find(conn, "walrus", mode, k=2, include_hidden=False)

    assert {r.chunk.id: r.chunk.hidden_suspect for r in everything} == {
        i: i.startswith("h") for i in texts
    }
    assert set(ids(everything)[:2]) == {"h1", "h2"}
    assert len(visible) == 2
    assert not any(r.chunk.hidden_suspect for r in visible)
    # In hybrid, a chunk that leaks into one ranking only has a low score, so look at them all.
    assert set(ids(find(conn, "walrus", mode, include_hidden=False))) == {"v1", "v2", "v3"}


def test_hidden_chunks_are_returned_by_default(conn: Conn) -> None:
    store(conn, {"a": "walrus"}, hidden={"a"})
    found = search(
        conn, FakeEmbedder(), "walrus", version="v1", strategy="fixed", mode="hybrid", k=1
    )
    assert [r.chunk.hidden_suspect for r in found] == [True]


@pytest.mark.parametrize("mode", MODES)
def test_k_cuts_the_list(conn: Conn, mode: SearchMode) -> None:
    store(conn, {f"c{n}": "walrus " + "filler " * n for n in range(6)})

    all_found = find(conn, "walrus", mode, k=100)

    assert len(all_found) == 6
    assert find(conn, "walrus", mode, k=3) == all_found[:3]
    assert find(conn, "walrus", mode, k=1) == all_found[:1]


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_is_an_error(conn: Conn, k: int) -> None:
    store(conn, {"a": "walrus"})
    with pytest.raises(ValueError, match="k must be at least 1"):
        find(conn, "walrus", "hybrid", k=k)


@pytest.mark.parametrize("mode", MODES)
def test_ties_are_ordered_by_id(conn: Conn, mode: SearchMode) -> None:
    # "B" comes before "a" byte by byte, which a language collation would not do.
    store(conn, dict.fromkeys(["c", "a", "B", "b"], "walrus"))
    assert ids(find(conn, "walrus", mode)) == ["B", "a", "b", "c"]
    assert ids(find(conn, "walrus", mode, k=2)) == ["B", "a"]


def test_a_query_is_embedded_once(conn: Conn) -> None:
    store(conn, {"a": "walrus"})
    fake = FakeEmbedder()
    modes: tuple[SearchMode, ...] = ("keyword", "vector", "vector", "hybrid")

    calls = []
    for mode in modes:
        search(conn, fake, "walrus", version="v1", strategy="fixed", mode=mode, k=1)
        calls.append(fake.calls)

    assert calls == [0, 1, 1, 1]
    assert fake.texts == [QUERY_PREFIX + "walrus"]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize(
    ("version", "strategy", "model"),
    [("v9", "fixed", "fake"), ("v2", "fixed", "fake"), ("v1", "section", "fake"),
     ("v1", "fixed", "other")],
    ids=["unknown version", "no embeddings", "other strategy", "other model"],
)  # fmt: skip
def test_what_is_not_indexed_raises(
    conn: Conn, mode: SearchMode, version: str, strategy: Strategy, model: str
) -> None:
    store(conn, {"a": "walrus"})
    store(conn, {"b": "walrus"}, version="v2")
    conn.execute("UPDATE chunks SET embedding = NULL, embedding_model = NULL WHERE id = 'b'")
    fake = FakeEmbedder(model)

    with pytest.raises(NotIndexedError, match=f"{version}.*{strategy}.*{model}"):
        search(conn, fake, "walrus", version=version, strategy=strategy, mode=mode, k=1)

    assert fake.calls == 0


def test_nothing_is_committed_for_the_caller(test_settings: DatabaseSettings) -> None:
    version = model = "search-commit-test"
    try:
        with connect(test_settings) as setup:
            store(setup, {"a": "walrus"}, version=version, model=model)
        with connect(test_settings) as fresh:  # idle, where a bare transaction() would commit
            search(
                fresh, FakeEmbedder(model), "tusks",
                version=version, strategy="fixed", mode="hybrid", k=1,
            )  # fmt: skip
            fresh.rollback()
            assert repo.load_cached_embeddings(fresh, model, [QUERY_PREFIX + "tusks"]) == {}
    finally:
        with connect(test_settings) as cleanup:
            cleanup.execute("DELETE FROM documents WHERE version = %s", (version,))
            cleanup.execute("DELETE FROM embedding_cache WHERE model_id = %s", (model,))


def _search_the_corpus(conn: Conn) -> list[list[ScoredChunk]]:
    for version in ("v1", "v2"):
        repo.save_document(conn, PdfSource(CORPUS / f"docs-{version}.pdf", version).load(), "hash")
        index_version(conn, version, FakeEmbedder())
    return [
        find(conn, query, mode, version=version, strategy=strategy)
        for query in ("How long is data kept?", "Which errors can a request return?")
        for version in ("v1", "v2")
        for strategy in STRATEGIES
        for mode in MODES
    ]


def test_two_runs_over_the_corpus_give_equal_results(conn: Conn) -> None:
    first = _search_the_corpus(conn)
    conn.rollback()

    assert _search_the_corpus(conn) == first
    assert all(first)
