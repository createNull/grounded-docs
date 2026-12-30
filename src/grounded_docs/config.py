"""Runtime settings, read from the environment and from `.env` in the working directory."""

from pathlib import Path

from pydantic import Field, PositiveInt, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

from grounded_docs.domain.document import SearchMode, Strategy


class DatabaseSettings(BaseSettings):
    """The POSTGRES_* variables that docker-compose.yml also reads."""

    model_config = SettingsConfigDict(
        env_prefix="POSTGRES_",
        env_file=".env",
        env_ignore_empty=True,
        extra="ignore",
        hide_input_in_errors=True,  # an error would otherwise print the password
    )

    user: str
    password: SecretStr
    db: str
    host: str = "localhost"
    port: int = 5432


class RetrievalSettings(BaseSettings):
    """GDOCS_CHUNKER and GDOCS_RETRIEVAL; docs/adr/0003-retrieval-config.md has the defaults."""

    model_config = SettingsConfigDict(
        env_prefix="GDOCS_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    chunker: Strategy = "fixed"
    retrieval: SearchMode = "hybrid"


class AgentSettings(BaseSettings):
    """GDOCS_AGENT_MODEL; docs/adr/0004-local-models.md has the default."""

    model_config = SettingsConfigDict(
        env_prefix="GDOCS_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    agent_model: str = "qwen3.5:9b-q4_K_M"


class ValidatorSettings(BaseSettings):
    """GDOCS_VALIDATOR, GDOCS_VALIDATOR_MODEL and GDOCS_VALIDATOR_PROMPT;
    docs/adr/0004-local-models.md has the default model."""

    model_config = SettingsConfigDict(
        env_prefix="GDOCS_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    validator: bool = True
    validator_model: str = "qwen3.5:2b-q4_K_M"
    validator_prompt: str = Field("validator.v1.md", pattern=r"^validator\.v[0-9]+\.md$")


class BudgetSettings(BaseSettings):
    """GDOCS_MAX_TOKENS and GDOCS_MAX_SECONDS, per run (one question). The defaults are several
    times what the longest run of the smoke test (T4.7) took."""

    model_config = SettingsConfigDict(
        env_prefix="GDOCS_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    max_tokens: PositiveInt = 100_000
    max_seconds: PositiveInt = 300


class TraceSettings(BaseSettings):
    """GDOCS_TRACE_DIR, the folder for one JSON file per question; off if it is not set. The files
    hold the question and text of the documents."""

    model_config = SettingsConfigDict(
        env_prefix="GDOCS_", env_file=".env", env_ignore_empty=True, extra="ignore"
    )

    trace_dir: Path | None = None
