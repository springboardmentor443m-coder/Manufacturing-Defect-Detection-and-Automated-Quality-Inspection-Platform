"""Application configuration for VisionInspect AI."""

import os
from pathlib import Path
from typing import List

from pydantic import BaseModel

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in bare environments
    load_dotenv = None


BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
REPO_ROOT = BACKEND_DIR.parent

if load_dotenv is not None:
    load_dotenv(BACKEND_DIR / ".env")


class Settings(BaseModel):
    """Centralized settings loaded from environment variables."""

    APP_NAME: str = os.getenv("APP_NAME", "VisionInspect AI")
    APP_VERSION: str = os.getenv("APP_VERSION", "0.1.0")
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")

    CORS_ORIGINS: str = os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    )

    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        f"sqlite:///{(BACKEND_DIR / 'visioninspect.db').as_posix()}",
    )

    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", str(BACKEND_DIR / "uploads"))
    RESULTS_DIR: str = os.getenv(
        "RESULTS_DIR", str(BACKEND_DIR / "inspection_results")
    )
    MODELS_DIR: str = os.getenv("MODELS_DIR", str(REPO_ROOT / "models"))

    MAX_UPLOAD_SIZE_MB: int = int(os.getenv("MAX_UPLOAD_SIZE_MB", "15"))
    ALLOWED_IMAGE_EXTENSIONS: str = os.getenv(
        "ALLOWED_IMAGE_EXTENSIONS", ".png,.jpg,.jpeg,.bmp,.webp"
    )

    # Optional demo authentication (must be configured via private backend/.env)
    DEMO_USER_EMAIL: str = os.getenv(
        "DEMO_USER_EMAIL", "inspector@visioninspect.local"
    )
    DEMO_USER_NAME: str = os.getenv("DEMO_USER_NAME", "Quality Inspector")
    DEMO_PASSWORD: str = os.getenv("DEMO_PASSWORD", "")

    @property
    def cors_origins_list(self) -> List[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def allowed_extensions_set(self) -> set[str]:
        return {
            ext.strip().lower()
            for ext in self.ALLOWED_IMAGE_EXTENSIONS.split(",")
            if ext.strip()
        }

    @property
    def max_upload_size_bytes(self) -> int:
        return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    def ensure_directories(self) -> None:
        Path(self.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.RESULTS_DIR).mkdir(parents=True, exist_ok=True)
        Path(self.MODELS_DIR).mkdir(parents=True, exist_ok=True)


settings = Settings()
