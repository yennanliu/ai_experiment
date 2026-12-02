"""Configuration from environment variables (see .env.example)."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

LLM_PROVIDERS = ("anthropic", "fake")
DEFAULT_MODEL = "claude-sonnet-5-5"


def _bool(raw: str | None) -> bool:
    return (raw or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_db_path: Path = Path("data/data.db")
    app_db_path: Path = Path("data/app.db")
    semantic_dir: Path = Path("semantic")
    static_dir: Path = Path("static")
    tz: str = "Asia/Taipei"
    strict_schema: bool = False
    llm_provider: str = "anthropic"
    llm_model: str = DEFAULT_MODEL
    llm_api_key: str | None = None

    def __post_init__(self) -> None:
        if self.llm_provider not in LLM_PROVIDERS:
            raise ValueError(f"LLM_PROVIDER must be one of {LLM_PROVIDERS}, got {self.llm_provider!r}")
        try:
            ZoneInfo(self.tz)
        except (ZoneInfoNotFoundError, ValueError) as exc:
            raise ValueError(f"TZ {self.tz!r} is not a known time zone") from exc

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        env = os.environ if env is None else env
        defaults = cls()

        def path(key: str, default: Path) -> Path:
            return Path(env[key]) if env.get(key) else default

        return cls(
            data_db_path=path("DATA_DB_PATH", defaults.data_db_path),
            app_db_path=path("APP_DB_PATH", defaults.app_db_path),
            semantic_dir=path("SEMANTIC_DIR", defaults.semantic_dir),
            static_dir=path("STATIC_DIR", defaults.static_dir),
            tz=env.get("TZ") or defaults.tz,
            strict_schema=_bool(env.get("STRICT_SCHEMA")),
            llm_provider=env.get("LLM_PROVIDER") or defaults.llm_provider,
            llm_model=env.get("LLM_MODEL") or defaults.llm_model,
            llm_api_key=env.get("LLM_API_KEY") or None,
        )
