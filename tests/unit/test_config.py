from pathlib import Path

import pytest
from pydantic import ValidationError

from grounded_docs.config import (
    AgentSettings,
    BudgetSettings,
    DatabaseSettings,
    RetrievalSettings,
    TraceSettings,
    ValidatorSettings,
)


@pytest.fixture(autouse=True)
def clean_environment(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No POSTGRES_* or GDOCS_* variables and no real `.env`."""
    monkeypatch.chdir(tmp_path)
    for name in ("USER", "PASSWORD", "DB", "HOST", "PORT"):
        monkeypatch.delenv(f"POSTGRES_{name}", raising=False)
    switches = ("AGENT_MODEL", "CHUNKER", "RETRIEVAL", "MAX_TOKENS", "MAX_SECONDS")
    for name in (*switches, "VALIDATOR", "VALIDATOR_MODEL", "VALIDATOR_PROMPT", "TRACE_DIR"):
        monkeypatch.delenv(f"GDOCS_{name}", raising=False)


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


def test_retrieval_defaults_also_for_blank_values() -> None:
    assert RetrievalSettings().model_dump() == {"chunker": "fixed", "retrieval": "hybrid"}
    write_env("GDOCS_CHUNKER=", "GDOCS_RETRIEVAL=", "POSTGRES_USER=u")
    assert RetrievalSettings().model_dump() == {"chunker": "fixed", "retrieval": "hybrid"}


def test_retrieval_is_switched_by_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    write_env("GDOCS_CHUNKER=section", "GDOCS_RETRIEVAL=vector")
    monkeypatch.setenv("GDOCS_RETRIEVAL", "keyword")
    assert RetrievalSettings().model_dump() == {"chunker": "section", "retrieval": "keyword"}


@pytest.mark.parametrize("name", ["GDOCS_CHUNKER", "GDOCS_RETRIEVAL"])
def test_an_unknown_retrieval_value_is_an_error(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "other")
    with pytest.raises(ValidationError):
        RetrievalSettings()


def test_agent_model_defaults_also_for_blank_values() -> None:
    assert AgentSettings().model_dump() == {"agent_model": "qwen3.5:9b-q4_K_M"}
    write_env("GDOCS_AGENT_MODEL=", "POSTGRES_USER=u")
    assert AgentSettings().model_dump() == {"agent_model": "qwen3.5:9b-q4_K_M"}


def test_agent_model_is_set_by_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    write_env("GDOCS_AGENT_MODEL=file-model")
    assert AgentSettings().agent_model == "file-model"
    monkeypatch.setenv("GDOCS_AGENT_MODEL", "env-model")
    assert AgentSettings().agent_model == "env-model"


def test_budget_defaults_also_for_blank_values() -> None:
    defaults = {"max_tokens": 100_000, "max_seconds": 300}
    assert BudgetSettings().model_dump() == defaults
    write_env("GDOCS_MAX_TOKENS=", "GDOCS_MAX_SECONDS=", "POSTGRES_USER=u")
    assert BudgetSettings().model_dump() == defaults


def test_budget_is_set_by_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    write_env("GDOCS_MAX_TOKENS=500", "GDOCS_MAX_SECONDS=60")
    monkeypatch.setenv("GDOCS_MAX_SECONDS", "90")
    assert BudgetSettings().model_dump() == {"max_tokens": 500, "max_seconds": 90}


@pytest.mark.parametrize("name", ["GDOCS_MAX_TOKENS", "GDOCS_MAX_SECONDS"])
@pytest.mark.parametrize("value", ["0", "-1", "many"])
def test_a_budget_cap_must_be_a_positive_number(
    monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ValidationError):
        BudgetSettings()


def test_validator_defaults_also_for_blank_values() -> None:
    defaults = {
        "validator": True,
        "validator_model": "qwen3.5:2b-q4_K_M",
        "validator_prompt": "validator.v1.md",
    }
    assert ValidatorSettings().model_dump() == defaults
    write_env("GDOCS_VALIDATOR=", "GDOCS_VALIDATOR_MODEL=", "GDOCS_VALIDATOR_PROMPT=")
    assert ValidatorSettings().model_dump() == defaults


def test_validator_is_set_by_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    write_env("GDOCS_VALIDATOR=off", "GDOCS_VALIDATOR_MODEL=file-model")
    monkeypatch.setenv("GDOCS_VALIDATOR_PROMPT", "validator.v12.md")
    assert ValidatorSettings().model_dump() == {
        "validator": False,
        "validator_model": "file-model",
        "validator_prompt": "validator.v12.md",
    }


@pytest.mark.parametrize("name", ["system.v1.md", "../validator.v1.md", "validator.v.md", "x"])
def test_only_a_validator_prompt_can_be_named(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv("GDOCS_VALIDATOR_PROMPT", name)
    with pytest.raises(ValidationError):
        ValidatorSettings()


def test_tracing_is_off_by_default_and_for_a_blank_value() -> None:
    assert TraceSettings().trace_dir is None
    write_env("GDOCS_TRACE_DIR=", "POSTGRES_USER=u")
    assert TraceSettings().trace_dir is None


def test_the_trace_folder_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    write_env("GDOCS_TRACE_DIR=file-traces")
    assert TraceSettings().trace_dir == Path("file-traces")
    monkeypatch.setenv("GDOCS_TRACE_DIR", "env-traces")
    assert TraceSettings().trace_dir == Path("env-traces")
