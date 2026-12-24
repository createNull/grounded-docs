"""Migrate the database in `config.attributes["settings"]`, else the environment's."""

from alembic import context
from sqlalchemy import create_engine, pool

from grounded_docs.config import DatabaseSettings
from grounded_docs.store.db import open_connection


def run_migrations() -> None:
    settings = context.config.attributes.get("settings") or DatabaseSettings()
    engine = create_engine(
        "postgresql+psycopg://",
        creator=lambda: open_connection(settings),  # keeps the password out of tracebacks
        poolclass=pool.NullPool,
    )
    with engine.connect() as connection:
        context.configure(connection=connection)
        with context.begin_transaction():
            context.run_migrations()


run_migrations()
