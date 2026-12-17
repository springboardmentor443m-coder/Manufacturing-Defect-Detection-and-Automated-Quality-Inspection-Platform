"""VisionInspect AI — FastAPI Application Factory."""

from __future__ import annotations

from typing import Any, Callable, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.exceptions import register_exception_handlers
from src.api.lifespan import build_lifespan
from src.api.middleware import RequestCorrelationMiddleware
from src.api.routes import (
    analytics_router,
    auth_router,
    health_router,
    inspections_router,
    models_router,
)
from src.core.config import Settings, get_settings
from src.inference.dispatcher import InferenceDispatcher
from src.inference.registry import ModelRegistry
from src.storage import ArtifactStore

API_VERSION = "1.0.0"


def create_app(
    settings: Optional[Settings] = None,
    *,
    session_factory_override: Optional[Callable[[], Any]] = None,
    registry_override: Optional[ModelRegistry] = None,
    dispatcher_override: Optional[InferenceDispatcher] = None,
    artifact_store_override: Optional[ArtifactStore] = None,
    verify_registry_on_startup: bool = True,
    strict_startup: Optional[bool] = None,
    require_database: Optional[bool] = None,
    warmup_on_startup: bool = False,
) -> FastAPI:
    """Constructs the FastAPI application without side effects on module import."""
    cfg = settings if settings is not None else get_settings()

    lifespan = build_lifespan(
        settings=cfg,
        session_factory_override=session_factory_override,
        registry_override=registry_override,
        dispatcher_override=dispatcher_override,
        artifact_store_override=artifact_store_override,
        verify_registry_on_startup=verify_registry_on_startup,
        strict_startup=strict_startup,
        require_database=require_database,
        warmup_on_startup=warmup_on_startup,
    )

    app = FastAPI(
        title=cfg.APP_NAME,
        version=API_VERSION,
        debug=cfg.DEBUG,
        lifespan=lifespan,
    )
    app.add_middleware(RequestCorrelationMiddleware)
    if cfg.CORS_ALLOW_ORIGINS:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(cfg.CORS_ALLOW_ORIGINS),
            allow_credentials=True,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["Content-Type", "X-Request-ID", "X-CSRF-Token"],
            expose_headers=["X-Request-ID", "X-Artifact-SHA256", "X-Artifact-Type"],
        )
    register_exception_handlers(app)

    app.include_router(health_router)
    app.include_router(auth_router)
    app.include_router(inspections_router)
    app.include_router(analytics_router)
    app.include_router(models_router)
    return app
