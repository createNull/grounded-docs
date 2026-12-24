"""The dimension of the embedding columns: 768, that of nomic-embed-text v1.5.

Revision ID: 0002
Revises: 0001
"""

from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | None = None
depends_on: str | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE chunks ALTER COLUMN embedding TYPE vector(768)")
    op.execute("ALTER TABLE embedding_cache ALTER COLUMN embedding TYPE vector(768)")


def downgrade() -> None:
    op.execute("ALTER TABLE chunks ALTER COLUMN embedding TYPE vector")
    op.execute("ALTER TABLE embedding_cache ALTER COLUMN embedding TYPE vector")
