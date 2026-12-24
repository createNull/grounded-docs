"""Searches the chunks of one version and strategy: by vector, by words, or both fused."""

from collections.abc import Sequence

from grounded_docs.domain.document import ScoredChunk, SearchMode, Strategy
from grounded_docs.retrieval.embedder import CachedEmbedder, Embedder
from grounded_docs.store.db import Conn
from grounded_docs.store.repository import is_indexed, search_by_vector, search_by_words

# k of reciprocal rank fusion, as Cormack, Clarke and Büttcher fixed it: "Reciprocal Rank Fusion
# outperforms Condorcet and individual Rank Learning Methods" (SIGIR 2009).
RRF_CONSTANT = 60


class NotIndexedError(ValueError):
    """No chunk of this version and strategy is embedded with this model."""


def fuse(rankings: Sequence[Sequence[str]], constant: int = RRF_CONSTANT) -> dict[str, float]:
    """Reciprocal rank fusion: the score of each ID, in order of falling score.

    An ID gets 1 / (constant + rank) from each ranking that has it, with ranks from 1. The sort
    is stable, so equal scores keep the order of first appearance: the first ranking wins a tie.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1 / (constant + rank)
    return dict(sorted(scores.items(), key=lambda entry: entry[1], reverse=True))


def search(
    conn: Conn,
    embedder: Embedder,
    query: str,
    *,
    version: str,
    strategy: Strategy,
    mode: SearchMode,
    k: int,
    include_hidden: bool = True,
    rrf_constant: int = RRF_CONSTANT,
) -> list[ScoredChunk]:
    """At most `k` chunks, best first. The version must not be ingested or indexed meanwhile.

    Never commits, but may cache the vector of the query. Commit soon after: another session with
    the same new query waits for that.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, not {k}")
    # Without this check, hybrid search of chunks without vectors would be keyword search.
    if not is_indexed(conn, version, strategy, embedder.model_id):
        raise NotIndexedError(
            f"version {version} has no {strategy} chunks embedded with {embedder.model_id}"
        )
    if mode == "keyword":
        return search_by_words(
            conn, version, strategy, query, limit=k, include_hidden=include_hidden
        )
    vector = CachedEmbedder(conn, embedder).query(query)
    # Fusion needs the complete rankings; a version has few enough chunks for that.
    by_vector = search_by_vector(
        conn,
        version,
        strategy,
        embedder.model_id,
        vector,
        limit=k if mode == "vector" else None,
        include_hidden=include_hidden,
    )
    if mode == "vector":
        return by_vector
    by_words = search_by_words(
        conn, version, strategy, query, limit=None, include_hidden=include_hidden
    )
    return _fused(by_vector, by_words, rrf_constant)[:k]


def _fused(first: list[ScoredChunk], second: list[ScoredChunk], constant: int) -> list[ScoredChunk]:
    chunks = {result.chunk.id: result.chunk for result in [*first, *second]}
    scores = fuse([[result.chunk.id for result in found] for found in (first, second)], constant)
    return [ScoredChunk(chunk=chunks[i], score=score) for i, score in scores.items()]
