"""Texts to vectors, with the database as a cache so that no text is embedded twice."""

from collections.abc import Sequence
from typing import Protocol

from grounded_docs.store.db import Conn
from grounded_docs.store.repository import load_cached_embeddings, save_cached_embeddings

Vector = list[float]

# These belong together: the dimension is the model's, and a migration pins it in the database
# (0002); the prefixes are the ones that the model's card requires.
MODEL_ID = "nomic-embed-text:v1.5"
DIMENSION = 768
DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "


class Embedder(Protocol):
    @property
    def model_id(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> list[Vector]:
        """One vector per text, in the same order."""
        ...


class CachedEmbedder:
    """Never commits: the caller owns the transaction, as with the repository."""

    def __init__(self, conn: Conn, embedder: Embedder) -> None:
        self._conn = conn
        self._embedder = embedder

    def documents(self, texts: Sequence[str]) -> list[Vector]:
        return self._cached([DOCUMENT_PREFIX + text for text in texts])

    def query(self, text: str) -> Vector:
        return self._cached([QUERY_PREFIX + text])[0]

    def _cached(self, texts: list[str]) -> list[Vector]:
        """The vectors as the cache holds them, so that the first and later runs agree."""
        model_id = self._embedder.model_id
        found = load_cached_embeddings(self._conn, model_id, texts)
        missing = [text for text in dict.fromkeys(texts) if text not in found]
        if missing:
            made = self._embedder.embed(missing)
            save_cached_embeddings(self._conn, model_id, dict(zip(missing, made, strict=True)))
            found |= load_cached_embeddings(self._conn, model_id, missing)
        return [found[text] for text in texts]
