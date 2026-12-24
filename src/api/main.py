"""VisionInspect AI — ASGI Entrypoint for Uvicorn / Gunicorn."""

from __future__ import annotations

from src.api.app import create_app

app = create_app()
