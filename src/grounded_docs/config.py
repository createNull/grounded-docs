"""Runtime settings, read from the environment and from `.env` in the working directory."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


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
