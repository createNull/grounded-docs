"""Makes a stored document searchable: its chunks and their embeddings."""

from grounded_docs.domain.document import Chunk, Strategy
from grounded_docs.retrieval.chunkers import chunk_fixed, chunk_sections
from grounded_docs.retrieval.embedder import CachedEmbedder, Embedder
from grounded_docs.store.db import Conn
from grounded_docs.store.repository import (
    load_document,
    lock_document,
    save_chunk_embeddings,
    save_chunks,
)


class UnknownVersionError(ValueError):
    """No document of this version is stored."""


def index_version(conn: Conn, version: str, embedder: Embedder) -> dict[Strategy, int]:
    """Replace the chunks of both strategies; returns how many each made. Never commits."""
    lock_document(conn, version)  # embedding takes seconds, in which an ingest could replace it
    document = load_document(conn, version)
    if document is None:
        raise UnknownVersionError(f"unknown version: {version}")
    chunks: dict[Strategy, list[Chunk]] = {
        "fixed": chunk_fixed(document),
        "section": chunk_sections(document),
    }
    every = [chunk for made in chunks.values() for chunk in made]
    # Embed before replacing anything, so that a failing model leaves the old index as it is.
    vectors = CachedEmbedder(conn, embedder).documents([chunk.text for chunk in every])
    for strategy, made in chunks.items():
        save_chunks(conn, version, strategy, made)
    embeddings = {chunk.id: vector for chunk, vector in zip(every, vectors, strict=True)}
    save_chunk_embeddings(conn, embedder.model_id, embeddings)
    return {strategy: len(made) for strategy, made in chunks.items()}
