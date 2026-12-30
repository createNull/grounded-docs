import traceback
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from alembic import command
from pydantic import SecretStr

from grounded_docs.config import DatabaseSettings
from grounded_docs.store import db
from grounded_docs.store.db import StoreError, connect, open_connection, session
from tests.integration.conftest import alembic_config

pytestmark = pytest.mark.integration


def use_session(settings: DatabaseSettings) -> None:
    with session(settings):
        pass


@pytest.mark.parametrize(
    "use",
    [
        open_connection,
        connect,
        use_session,
        lambda settings: command.upgrade(alembic_config(settings), "head"),
    ],
    ids=["open_connection", "connect", "session", "migrate"],
)
def test_failed_connection_does_not_show_the_password(
    test_settings: DatabaseSettings, use: Callable[[DatabaseSettings], object]
) -> None:
    unreachable = test_settings.model_copy(update={"port": 1, "password": SecretStr("fake-secret")})
    with pytest.raises(Exception, match="connection") as caught:
        use(unreachable)

    # pytest prints the arguments of every frame it shows, and psycopg's include the password.
    shown = traceback.TracebackException.from_exception(caught.value, capture_locals=True)
    assert "fake-secret" not in "".join(shown.format())


def test_connect_closes_the_connection_when_the_vector_type_is_missing(
    test_settings: DatabaseSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[psycopg.Connection[Any]] = []

    def fail(conn: psycopg.Connection[Any]) -> None:
        opened.append(conn)
        raise psycopg.ProgrammingError("vector type not found in the database")

    monkeypatch.setattr(db, "register_vector", fail)
    with pytest.raises(psycopg.ProgrammingError):
        connect(test_settings)
    assert [conn.closed for conn in opened] == [True]


def test_a_session_says_how_to_start_or_set_up_the_database(
    test_settings: DatabaseSettings, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(StoreError, match="`make up` starts: connection"):
        use_session(test_settings.model_copy(update={"port": 1}))

    def fail(conn: object) -> None:
        raise psycopg.ProgrammingError("vector type not found in the database")

    monkeypatch.setattr(db, "register_vector", fail)
    with pytest.raises(StoreError, match="run `make migrate`"):
        use_session(test_settings)


def test_a_failed_statement_shows_no_text_of_its_values(test_settings: DatabaseSettings) -> None:
    with pytest.raises(StoreError) as caught, session(test_settings) as conn:
        conn.execute("SELECT %s::jsonb", ('{"text": "secret ferns \\u0000"}',))
    assert str(caught.value) == "Postgres failed: unsupported Unicode escape sequence"


def test_a_lost_connection_is_a_store_error(test_settings: DatabaseSettings) -> None:
    with pytest.raises(StoreError, match="Postgres failed: "), session(test_settings) as conn:
        conn.execute("SELECT pg_terminate_backend(pg_backend_pid())")


def test_a_session_commits_unless_it_fails(test_settings: DatabaseSettings) -> None:
    insert = "INSERT INTO documents (version, file_sha256) VALUES ('session-test', %s)"
    count = "SELECT count(*) FROM documents WHERE version = 'session-test'"
    with pytest.raises(RuntimeError), session(test_settings) as conn:
        conn.execute(insert, ("0" * 64,))
        raise RuntimeError
    with session(test_settings) as conn:
        assert conn.execute(count).fetchone() == (0,)
        conn.execute(insert, ("0" * 64,))
    with session(test_settings) as conn:
        assert conn.execute(count).fetchone() == (1,)
        conn.execute("DELETE FROM documents WHERE version = 'session-test'")
