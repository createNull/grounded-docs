"""Reads and writes of documents, chunks and embeddings.

Every function takes a connection from `db.connect` and never commits: the caller owns the
transaction. Write inside `with connect(settings) as conn:`, which commits at the end, or call
`conn.commit()`. After a read, `with conn.transaction():` is only a savepoint and commits nothing.
"""

import hashlib
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

from pgvector import Vector
from psycopg import Connection
from psycopg.pq import TransactionStatus
from psycopg.types.json import Jsonb

from grounded_docs.domain.document import (
    Block,
    Chunk,
    Document,
    ScoredChunk,
    Section,
    Strategy,
)

# The columns that _chunk reads, in its order, from the chunks table as c.
_CHUNK_COLUMNS = (
    "c.id, c.section_id, c.heading_path, c.page_start, c.page_end, c.strategy,"
    " c.text, c.hidden_suspect"
)


@contextmanager
def _atomic(conn: Connection[Any]) -> Iterator[None]:
    """`conn.transaction()` that leaves the commit to the caller.

    On an idle non-autocommit connection psycopg makes the block the outer transaction and
    commits it on exit, so the caller's transaction is opened first.
    """
    if not conn.autocommit and conn.info.transaction_status == TransactionStatus.IDLE:
        conn.execute("SELECT 1")
    with conn.transaction():
        yield


def save_document(conn: Connection[Any], document: Document, file_sha256: str) -> None:
    """Store a version, replacing it (and dropping its chunks) if it exists."""
    with _atomic(conn):
        conn.execute("DELETE FROM documents WHERE version = %s", (document.version,))
        conn.execute(
            "INSERT INTO documents (version, file_sha256) VALUES (%s, %s)",
            (document.version, file_sha256),
        )
        conn.cursor().executemany(
            "INSERT INTO sections (version, section_id, position, heading_path, blocks)"
            " VALUES (%s, %s, %s, %s, %s)",
            [
                (
                    document.version,
                    section.section_id,
                    position,
                    list(section.heading_path),
                    Jsonb([block.model_dump(mode="json") for block in section.blocks]),
                )
                for position, section in enumerate(document.sections)
            ],
        )


def lock_document(conn: Connection[Any], version: str) -> None:
    """Make other writers of a stored version wait until the caller's transaction ends."""
    conn.execute("SELECT 1 FROM documents WHERE version = %s FOR UPDATE", (version,))


def load_document(conn: Connection[Any], version: str) -> Document | None:
    rows = conn.execute(
        "SELECT section_id, heading_path, blocks FROM sections"
        " WHERE version = %s ORDER BY position",
        (version,),
    ).fetchall()
    if not rows:  # a Document has at least one section
        return None
    return Document(version=version, sections=tuple(_section(row) for row in rows))


def _section(row: Sequence[Any]) -> Section:
    section_id, heading_path, blocks = row
    return Section(
        section_id=section_id,
        heading_path=tuple(heading_path),
        blocks=tuple(Block.model_validate(block) for block in blocks),
    )


def load_section(conn: Connection[Any], version: str, section_id: str) -> Section | None:
    row = conn.execute(
        "SELECT section_id, heading_path, blocks FROM sections"
        " WHERE version = %s AND section_id = %s",
        (version, section_id),
    ).fetchone()
    return None if row is None else _section(row)


def load_versions(conn: Connection[Any]) -> list[str]:
    """The stored versions, compared byte by byte: "v10" comes before "v2"."""
    rows = conn.execute('SELECT version FROM documents ORDER BY version COLLATE "C"').fetchall()
    return [str(row[0]) for row in rows]


def load_file_sha256(conn: Connection[Any], version: str) -> str | None:
    row = conn.execute(
        "SELECT file_sha256 FROM documents WHERE version = %s", (version,)
    ).fetchone()
    return None if row is None else str(row[0])


def save_chunks(
    conn: Connection[Any], version: str, strategy: Strategy, chunks: Sequence[Chunk]
) -> None:
    """Replace all chunks of one version and strategy; their embeddings go with them."""
    for chunk in chunks:
        if (chunk.doc_version, chunk.strategy) != (version, strategy):
            raise ValueError(
                f"chunk {chunk.id} is for {chunk.doc_version}/{chunk.strategy},"
                f" not {version}/{strategy}"
            )
    with _atomic(conn):
        conn.execute("DELETE FROM chunks WHERE version = %s AND strategy = %s", (version, strategy))
        conn.cursor().executemany(
            "INSERT INTO chunks (id, version, section_id, strategy, heading_path,"
            " page_start, page_end, text, hidden_suspect)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    chunk.id,
                    chunk.doc_version,
                    chunk.section_id,
                    chunk.strategy,
                    list(chunk.heading_path),
                    chunk.page_start,
                    chunk.page_end,
                    chunk.text,
                    chunk.hidden_suspect,
                )
                for chunk in chunks
            ],
        )


def _chunk(version: str, row: Sequence[Any]) -> Chunk:
    chunk_id, section_id, heading_path, page_start, page_end, strategy, text, hidden = row
    return Chunk(
        id=chunk_id,
        doc_version=version,
        section_id=section_id,
        heading_path=tuple(heading_path),
        page_start=page_start,
        page_end=page_end,
        strategy=strategy,
        text=text,
        hidden_suspect=hidden,
    )


def load_chunks(conn: Connection[Any], version: str, strategy: Strategy) -> list[Chunk]:
    """Chunks in the order of their sections, then by ID (compared byte by byte)."""
    rows = conn.execute(
        f"SELECT {_CHUNK_COLUMNS}"
        " FROM chunks c JOIN sections s USING (version, section_id)"
        " WHERE c.version = %s AND c.strategy = %s"
        ' ORDER BY s.position, c.id COLLATE "C"',
        (version, strategy),
    ).fetchall()
    return [_chunk(version, row) for row in rows]


def is_indexed(conn: Connection[Any], version: str, strategy: Strategy, model_id: str) -> bool:
    """Whether a chunk of this version and strategy is embedded with this model."""
    row = conn.execute(
        "SELECT EXISTS (SELECT 1 FROM chunks"
        " WHERE version = %s AND strategy = %s AND embedding_model = %s)",
        (version, strategy, model_id),
    ).fetchone()
    return row is not None and bool(row[0])


def _scored(version: str, rows: Sequence[Sequence[Any]]) -> list[ScoredChunk]:
    """Rows of _CHUNK_COLUMNS followed by the score."""
    return [ScoredChunk(chunk=_chunk(version, row[:-1]), score=row[-1]) for row in rows]


def search_by_vector(
    conn: Connection[Any],
    version: str,
    strategy: Strategy,
    model_id: str,
    vector: Sequence[float],
    *,
    limit: int | None,
    include_hidden: bool,
) -> list[ScoredChunk]:
    """Best first by cosine similarity, over every chunk embedded with this model."""
    rows = conn.execute(
        f"SELECT {_CHUNK_COLUMNS}, 1 - (c.embedding <=> %s) AS score FROM chunks c"
        " WHERE c.version = %s AND c.strategy = %s AND c.embedding_model = %s"
        " AND (%s OR NOT c.hidden_suspect)"
        ' ORDER BY score DESC, c.id COLLATE "C" LIMIT %s',
        (Vector(list(vector)), version, strategy, model_id, include_hidden, limit),
    ).fetchall()
    return _scored(version, rows)


def search_by_words(
    conn: Connection[Any],
    version: str,
    strategy: Strategy,
    query: str,
    *,
    limit: int | None,
    include_hidden: bool,
) -> list[ScoredChunk]:
    """The chunks that have any word of the query, best first by ts_rank."""
    # plainto_tsquery reads no operators, so a query cannot inject any. It joins the words with
    # AND; replacing the separator with its quotes, not a bare &, leaves a URL with & whole.
    rows = conn.execute(
        f"SELECT {_CHUNK_COLUMNS}, ts_rank(c.search, q.words) AS score FROM chunks c,"
        " (SELECT replace(plainto_tsquery('english', %s)::text,"
        " ''' & ''', ''' | ''')::tsquery AS words) q"
        " WHERE c.version = %s AND c.strategy = %s AND c.search @@ q.words"
        " AND (%s OR NOT c.hidden_suspect)"
        ' ORDER BY score DESC, c.id COLLATE "C" LIMIT %s',
        (query, version, strategy, include_hidden, limit),
    ).fetchall()
    return _scored(version, rows)


def save_chunk_embeddings(
    conn: Connection[Any], model_id: str, embeddings: Mapping[str, Sequence[float]]
) -> None:
    """Set the embedding of each chunk by ID; an unknown ID raises and nothing is changed."""
    with _atomic(conn):
        for chunk_id, vector in embeddings.items():
            cursor = conn.execute(
                "UPDATE chunks SET embedding = %s, embedding_model = %s WHERE id = %s",
                (Vector(list(vector)), model_id, chunk_id),
            )
            if cursor.rowcount != 1:
                raise ValueError(f"unknown chunk id: {chunk_id}")


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_cached_embeddings(
    conn: Connection[Any], model_id: str, texts: Sequence[str]
) -> dict[str, list[float]]:
    """The cached vectors by text; a text without one is absent."""
    by_hash = {_text_sha256(text): text for text in texts}
    rows = conn.execute(
        "SELECT text_sha256, embedding FROM embedding_cache"
        " WHERE model_id = %s AND text_sha256 = ANY(%s)",
        (model_id, list(by_hash)),
    ).fetchall()
    return {by_hash[digest]: vector.to_list() for digest, vector in rows}


def save_cached_embeddings(
    conn: Connection[Any], model_id: str, embeddings: Mapping[str, Sequence[float]]
) -> None:
    """Cache vectors by model and text; an entry that exists is kept as it is."""
    with _atomic(conn):
        conn.cursor().executemany(
            "INSERT INTO embedding_cache (model_id, text_sha256, embedding)"
            " VALUES (%s, %s, %s) ON CONFLICT (model_id, text_sha256) DO NOTHING",
            [
                (model_id, _text_sha256(text), Vector(list(vector)))
                for text, vector in embeddings.items()
            ],
        )
