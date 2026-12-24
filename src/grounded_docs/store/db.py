"""Connections to Postgres."""

from typing import Any

import psycopg
from pgvector.psycopg import register_vector

from grounded_docs.config import DatabaseSettings

# For modules that pass a connection on: only `store` may import the driver.
Conn = psycopg.Connection[Any]


def open_connection(
    settings: DatabaseSettings, *, autocommit: bool = False
) -> psycopg.Connection[Any]:
    """A plain connection, usable before the migrations have created the vector type."""
    try:
        return psycopg.connect(
            host=settings.host,
            port=settings.port,
            dbname=settings.db,
            user=settings.user,
            password=settings.password.get_secret_value(),
            autocommit=autocommit,
        )
    except psycopg.OperationalError as exc:
        # A traceback through psycopg can show its arguments, and they include the password.
        raise psycopg.OperationalError(str(exc)) from None


def connect(settings: DatabaseSettings) -> psycopg.Connection[Any]:
    """A connection to a migrated database, with the pgvector types registered."""
    conn = open_connection(settings)
    try:
        register_vector(conn)
    except psycopg.Error:
        conn.close()
        raise
    return conn
