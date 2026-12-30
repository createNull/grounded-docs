"""Connections to Postgres."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import psycopg
from pgvector.psycopg import register_vector

from grounded_docs.config import DatabaseSettings

# For modules that pass a connection on: only `store` may import the driver.
Conn = psycopg.Connection[Any]


class StoreError(Exception):
    """Postgres cannot be used, or it failed. The text shows no password, and only the main line of
    an error of Postgres."""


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


@contextmanager
def session(settings: DatabaseSettings) -> Iterator[Conn]:
    """`with connect(settings) as conn:` for the entry points, which cannot catch the errors of the
    driver: they become a `StoreError`."""
    try:
        conn = connect(settings)
    except psycopg.OperationalError as error:
        first = str(error).partition("\n")[0]  # the rest repeats it for each address of the host
        message = f"cannot connect to Postgres, which `make up` starts: {first}"
        raise StoreError(message) from None
    except psycopg.ProgrammingError:  # the only one here: there is no vector type
        raise StoreError("the database is not set up; run `make migrate`") from None
    try:
        with conn:
            yield conn
    except psycopg.Error as error:
        # Not the detail and the context of the error, which can hold text of a document.
        raise StoreError(f"Postgres failed: {error.diag.message_primary or error}") from None
