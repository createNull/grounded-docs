"""Check that the local Postgres from docker-compose.yml accepts connections and has pgvector.

Dev-only script: it lives outside the grounded_docs package, so the "only store talks to the
database" boundary (CLAUDE.md) doesn't apply here.
"""

import os
import re
import sys
from pathlib import Path
from typing import Any

import psycopg

ENV_FILE = Path(__file__).resolve().parent.parent / ".env"

# Plain values only, so this parser and Docker Compose always read the same value.
_PLAIN_LINE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=[^\s#$\"'\\]*")


def load_env_file(path: Path) -> None:
    """Load KEY=value lines from `path` without overriding variables already set."""
    if not path.is_file():
        return
    for number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if not _PLAIN_LINE.fullmatch(line):
            raise ValueError(
                f"{path.name} line {number}: use plain KEY=value "
                "(no quotes, spaces, '#', '$', backslashes or 'export')"
            )
        key, value = line.split("=", 1)
        os.environ.setdefault(key, value)


def required_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise ValueError(f"{name} is not set")
    return value


def enable_pgvector(conn: psycopg.Connection[Any]) -> str:
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    row = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
    if row is None:
        raise ValueError("pgvector extension is not installed")
    return str(row[0])


def main() -> int:
    try:
        load_env_file(ENV_FILE)
        host = os.environ.get("POSTGRES_HOST") or "localhost"
        port = os.environ.get("POSTGRES_PORT") or "5432"
        dbname = required_env("POSTGRES_DB")
        with psycopg.connect(
            host=host,
            port=port,
            dbname=dbname,
            user=required_env("POSTGRES_USER"),
            password=required_env("POSTGRES_PASSWORD"),
        ) as conn:
            version = enable_pgvector(conn)
    except (ValueError, psycopg.Error) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"OK: connected to {dbname} at {host}:{port}, pgvector {version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
