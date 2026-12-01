import os
from pathlib import Path

import pytest

from tools.db_check import load_env_file

SENTINEL = "S3NT1NEL"


@pytest.fixture
def env(monkeypatch: pytest.MonkeyPatch) -> dict[str, str]:
    fake: dict[str, str] = {}
    monkeypatch.setattr(os, "environ", fake)
    return fake


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / ".env"
    path.write_text(text, encoding="utf-8")
    return path


def _loaded(env: dict[str, str]) -> dict[str, str]:
    """The stubbed environment minus the variables pytest itself sets."""
    return {key: value for key, value in env.items() if not key.startswith("PYTEST_")}


def test_loads_plain_values_and_skips_comments(tmp_path: Path, env: dict[str, str]) -> None:
    load_env_file(_write(tmp_path, "# local\n\nPOSTGRES_USER=gdocs\nGDOCS_CHUNKER=\n"))
    assert _loaded(env) == {"POSTGRES_USER": "gdocs", "GDOCS_CHUNKER": ""}


def test_existing_environment_wins(tmp_path: Path, env: dict[str, str]) -> None:
    env["POSTGRES_PORT"] = "5433"
    load_env_file(_write(tmp_path, "POSTGRES_PORT=5432\n"))
    assert env["POSTGRES_PORT"] == "5433"


def test_missing_file_is_ignored(tmp_path: Path, env: dict[str, str]) -> None:
    load_env_file(tmp_path / ".env")
    assert _loaded(env) == {}


@pytest.mark.parametrize(
    "line",
    [
        f'P="{SENTINEL}"',
        f"P='{SENTINEL}'",
        f"P={SENTINEL}$x",
        f"P={SENTINEL} # note",
        f"export P={SENTINEL}",
        f"P={SENTINEL}\\n",
        f"P={SENTINEL} two",
    ],
)
def test_rejects_values_compose_reads_differently(
    tmp_path: Path, env: dict[str, str], line: str
) -> None:
    with pytest.raises(ValueError, match="line 1") as info:
        load_env_file(_write(tmp_path, f"{line}\n"))
    assert SENTINEL not in str(info.value)
    assert _loaded(env) == {}
