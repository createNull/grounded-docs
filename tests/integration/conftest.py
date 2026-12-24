"""A database of its own, `<POSTGRES_DB>_test`, so the developer's data is never touched."""

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql

from grounded_docs.config import DatabaseSettings
from grounded_docs.store.db import connect, open_connection

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def alembic_config(settings: DatabaseSettings) -> Config:
    return Config(toml_file=PYPROJECT, attributes={"settings": settings})


def _drop_database(admin: psycopg.Connection[Any], name: str) -> None:
    if not name.endswith("_test"):
        raise ValueError("refusing to drop a database whose name does not end in _test")
    admin.execute(sql.SQL("DROP DATABASE IF EXISTS {}").format(sql.Identifier(name)))


@pytest.fixture(scope="session")
def test_settings() -> Iterator[DatabaseSettings]:
    main = DatabaseSettings()
    name = f"{main.db}_test"
    with open_connection(main, autocommit=True) as admin:
        _drop_database(admin, name)
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
    settings = main.model_copy(update={"db": name})
    try:
        command.upgrade(alembic_config(settings), "head")
        yield settings
    finally:
        with open_connection(main, autocommit=True) as admin:
            _drop_database(admin, name)


@pytest.fixture
def conn(test_settings: DatabaseSettings) -> Iterator[psycopg.Connection[Any]]:
    """A connection with an open transaction that is rolled back after the test."""
    connection = connect(test_settings)
    try:
        connection.execute("SELECT 1")
        yield connection
    finally:
        connection.rollback()
        connection.close()
