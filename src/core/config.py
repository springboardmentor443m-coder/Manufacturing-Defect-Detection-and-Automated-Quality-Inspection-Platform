"""VisionInspect AI — Centralized Runtime Settings (Pydantic v2 / pydantic-settings).

Defines environment-overridable runtime configuration without importing ML models,
loading checkpoints, creating directories, or reading credentials from YAML.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

ALLOWED_APP_ENVS: tuple[str, ...] = ("development", "staging", "production", "test")
ALLOWED_ML_DEVICES: tuple[str, ...] = ("cpu", "cuda", "auto")
ALLOWED_PATCHCORE_PROTOCOLS: tuple[str, ...] = ("protocol_b", "protocol_a")
ALLOWED_LOG_LEVELS: tuple[str, ...] = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")
ALLOWED_DATABASE_SCHEMES: tuple[str, ...] = ("postgresql+asyncpg",)

_CUDA_INDEX_RE = re.compile(r"^cuda:[0-9]+$")


class Settings(BaseSettings):
    """Runtime settings for VisionInspect AI backend and configuration loading."""

    model_config = SettingsConfigDict(
        env_prefix="",
        case_sensitive=False,
        extra="ignore",
        str_strip_whitespace=True,
        hide_input_in_errors=True,
    )

    APP_NAME: str = "VisionInspect AI"
    APP_ENV: Literal["development", "staging", "production", "test"] = "development"
    DEBUG: bool = False

    ML_DEVICE: str = "cpu"
    PATCHCORE_PROTOCOL: str = "protocol_b"

    ARTIFACT_STORE_ROOT: Path = Path("artifacts/inspections")
    MODEL_ARTIFACT_ROOT: Path = Path("artifacts/models")
    QUALITY_POLICY_DIR: Path = Path("configs/quality")

    INFERENCE_TIMEOUT_SEC: float = Field(default=5.0, gt=0.0, le=300.0)
    SHUTDOWN_GRACE_PERIOD_SEC: float = Field(default=30.0, gt=0.0, le=300.0)
    MAX_CONCURRENT_INFERENCES: int = Field(default=2, ge=1, le=32)
    MAX_UPLOAD_SIZE_MB: int = Field(default=15, ge=1, le=200)
    CORS_ALLOW_ORIGINS: List[str] = Field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
        ]
    )

    # Kept unset (None) until deployment/environment supplies a connection URI.
    # Wrapped in SecretStr so credentials never appear in repr(), str(), or logs.
    DATABASE_URL: Optional[SecretStr] = None
    DB_POOL_SIZE: int = Field(default=5, ge=1, le=100)
    DB_MAX_OVERFLOW: int = Field(default=10, ge=0, le=100)
    DB_POOL_TIMEOUT_SEC: float = Field(default=30.0, gt=0.0, le=300.0)
    DB_POOL_RECYCLE_SEC: int = Field(default=1800, ge=60, le=86400)
    DB_ECHO: bool = False

    LOG_LEVEL: str = "INFO"

    @field_validator("APP_NAME")
    @classmethod
    def _validate_app_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("APP_NAME must be a non-empty string.")
        return cleaned

    @field_validator("APP_ENV", mode="before")
    @classmethod
    def _normalize_app_env(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("ML_DEVICE")
    @classmethod
    def _validate_ml_device(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm in ALLOWED_ML_DEVICES or _CUDA_INDEX_RE.match(norm):
            return norm
        raise ValueError(
            f"Unsupported ML_DEVICE {value!r}. Expected one of {ALLOWED_ML_DEVICES} or 'cuda:<index>'."
        )

    @field_validator("PATCHCORE_PROTOCOL")
    @classmethod
    def _validate_patchcore_protocol(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm not in ALLOWED_PATCHCORE_PROTOCOLS:
            raise ValueError(
                f"Unsupported PATCHCORE_PROTOCOL {value!r}. Expected one of {ALLOWED_PATCHCORE_PROTOCOLS}."
            )
        return norm

    @field_validator("INFERENCE_TIMEOUT_SEC", "SHUTDOWN_GRACE_PERIOD_SEC")
    @classmethod
    def _validate_timeout_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Timeout settings must be finite.")
        return float(value)

    @field_validator("DATABASE_URL")
    @classmethod
    def _validate_database_url(cls, value: Optional[SecretStr]) -> Optional[SecretStr]:
        if value is None:
            return None
        raw = value.get_secret_value().strip()
        if not raw:
            raise ValueError("DATABASE_URL cannot be empty when set.")
        parsed = urlsplit(raw)
        scheme = parsed.scheme.lower()
        if scheme not in ALLOWED_DATABASE_SCHEMES:
            raise ValueError(
                f"Unsupported DATABASE_URL scheme {scheme!r}. Expected one of {ALLOWED_DATABASE_SCHEMES}."
            )
        if not parsed.hostname or not parsed.path or parsed.path == "/":
            raise ValueError(
                "DATABASE_URL must specify host and database name without exposing credentials."
            )
        return SecretStr(raw)

    @field_validator("DB_POOL_TIMEOUT_SEC")
    @classmethod
    def _validate_db_pool_timeout_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("DB_POOL_TIMEOUT_SEC must be finite.")
        return float(value)

    @field_validator("LOG_LEVEL")
    @classmethod
    def _validate_log_level(cls, value: str) -> str:
        norm = value.strip().upper()
        if norm not in ALLOWED_LOG_LEVELS:
            raise ValueError(
                f"Unsupported LOG_LEVEL {value!r}. Expected one of {ALLOWED_LOG_LEVELS}."
            )
        return norm

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum accepted image payload size in bytes."""
        return int(self.MAX_UPLOAD_SIZE_MB) * 1024 * 1024

    def safe_model_dump(self) -> Dict[str, Any]:
        """Returns a log-safe dictionary representation with masked secrets."""
        raw = self.model_dump()
        if self.DATABASE_URL is not None:
            raw["DATABASE_URL"] = "***"
        return raw


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Returns cached runtime Settings instance."""
    return Settings()
