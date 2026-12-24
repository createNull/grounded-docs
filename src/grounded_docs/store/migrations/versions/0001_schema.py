"""Documents, sections, chunks and the embedding cache.

Revision ID: 0001
Revises:
"""

from alembic import op

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute(
        """
        CREATE TABLE documents (
            version text PRIMARY KEY,
            file_sha256 text NOT NULL,
            ingested_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute(
        """
        CREATE TABLE sections (
            version text NOT NULL REFERENCES documents ON DELETE CASCADE,
            section_id text NOT NULL,
            position int NOT NULL,
            heading_path text[] NOT NULL,
            blocks jsonb NOT NULL,
            PRIMARY KEY (version, section_id),
            UNIQUE (version, position)
        )
        """
    )
    # vector has no dimension until the embedding model is chosen (T3.2 pins it). Neither it nor
    # the full-text column has an index: a version has a few hundred chunks, which are all scanned.
    op.execute(
        """
        CREATE TABLE chunks (
            id text PRIMARY KEY,
            version text NOT NULL,
            section_id text NOT NULL,
            strategy text NOT NULL CHECK (strategy IN ('fixed', 'section')),
            heading_path text[] NOT NULL,
            page_start int NOT NULL,
            page_end int NOT NULL,
            text text NOT NULL,
            hidden_suspect boolean NOT NULL,
            embedding vector,
            embedding_model text,
            search tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED,
            FOREIGN KEY (version, section_id) REFERENCES sections ON DELETE CASCADE,
            CHECK (page_start <= page_end),
            CHECK ((embedding IS NULL) = (embedding_model IS NULL))
        )
        """
    )
    op.execute("CREATE INDEX chunks_version_strategy_idx ON chunks (version, strategy)")
    op.execute(
        """
        CREATE TABLE embedding_cache (
            model_id text NOT NULL,
            text_sha256 text NOT NULL,
            embedding vector NOT NULL,
            PRIMARY KEY (model_id, text_sha256)
        )
        """
    )


def downgrade() -> None:
    # The extension stays: tools/db_check.py may have created it.
    op.execute("DROP TABLE embedding_cache, chunks, sections, documents")
