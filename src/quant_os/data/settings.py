"""Runtime settings loaded from environment variables / a git-ignored ``.env``.

API keys are held as ``SecretStr`` so they never appear in reprs or logs.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-backed configuration (CLAUDE.md rule 6)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    tiingo_api_key: SecretStr | None = Field(default=None, alias="TIINGO_API_KEY")
    fred_api_key: SecretStr | None = Field(default=None, alias="FRED_API_KEY")
    data_dir: Path = Field(default=Path("data"), alias="QOS_DATA_DIR")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "processed" / "quant_os.duckdb"
