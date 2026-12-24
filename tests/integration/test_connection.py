import traceback
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from alembic import command
from pydantic import SecretStr

from grounded_docs.config import DatabaseSettings
from grounded_docs.store import db
from grounded_docs.store.db import connect, open_connection
from tests.integration.conftest import alembic_config

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "use",
    [open_connection, connect, lambda settings: command.upgrade(alembic_config(settings), "head")],
    ids=["open_connection", "connect", "migrate"],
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
