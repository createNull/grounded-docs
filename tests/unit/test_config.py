from pathlib import Path

import pytest
from pydantic import ValidationError

from grounded_docs.config import DatabaseSettings


@pytest.fixture(autouse=True)
def clean_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No POSTGRES_* variables and no real `.env`."""
    monkeypatch.chdir(tmp_path)
    for name in ("USER", "PASSWORD", "DB", "HOST", "PORT"):
        monkeypatch.delenv(f"POSTGRES_{name}", raising=False)


def write_env(*lines: str) -> None:
    Path(".env").write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_reads_env_file_ignoring_blanks_and_other_keys() -> None:
    write_env(
        "POSTGRES_USER=u",
        "POSTGRES_PASSWORD=fake-secret",
        "POSTGRES_DB=d",
        "POSTGRES_HOST=",
        "POSTGRES_PORT=",
        "GDOCS_CHUNKER=",
        "POSTGRES_OTHER=x",
        "UNRELATED=y",
    )
    settings = DatabaseSettings()
    assert (settings.user, settings.db) == ("u", "d")
    assert (settings.host, settings.port) == ("localhost", 5432)
    assert settings.password.get_secret_value() == "fake-secret"
    assert "fake-secret" not in repr(settings)


def test_environment_wins_over_env_file_and_empty_counts_as_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    write_env("POSTGRES_USER=file", "POSTGRES_PASSWORD=fake", "POSTGRES_DB=d")
    monkeypatch.setenv("POSTGRES_USER", "env")
    monkeypatch.setenv("POSTGRES_DB", "")
    settings = DatabaseSettings()
    assert (settings.user, settings.db) == ("env", "d")


def test_error_does_not_show_the_password() -> None:
    write_env("POSTGRES_USER=u", "POSTGRES_PASSWORD=fake-secret")
    with pytest.raises(ValidationError) as caught:
        DatabaseSettings()
    assert "db" in str(caught.value)
    assert "fake-secret" not in str(caught.value)
