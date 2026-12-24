"""VisionInspect AI — Container Liveness and Readiness Endpoints."""

from __future__ import annotations

import asyncio
import logging
from typing import Dict

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import text

from src.api.dependencies import get_container
from src.api.lifespan import AppContainer
from src.api.schemas.health import (
    LivenessResponse,
    ReadinessDependenciesSchema,
    ReadinessResponse,
    WorkerPoolHealthSchema,
)

logger = logging.getLogger("visioninspect.api.health")

router = APIRouter(tags=["Health"])

_API_VERSION = "1.0.0"
_DB_CHECK_TIMEOUT_SEC = 2.0


@router.get(
    "/health",
    response_model=LivenessResponse,
    summary="Process liveness probe (does not depend on external infrastructure)",
)
async def get_liveness(
    container: AppContainer = Depends(get_container),
) -> LivenessResponse:
    return LivenessResponse(
        status="ok",
        service=container.settings.APP_NAME,
        version=_API_VERSION,
    )


async def _check_database_connectivity(container: AppContainer) -> str:
    if container.session_factory is None:
        return "not_configured"
    session = container.session_factory()
    try:
        await asyncio.wait_for(
            session.execute(text("SELECT 1")),
            timeout=_DB_CHECK_TIMEOUT_SEC,
        )
        return "ok"
    except Exception as exc:
        logger.warning("Readiness database check failed: %s", type(exc).__name__)
        return "unavailable"
    finally:
        try:
            await session.close()
        except Exception:
            pass


@router.get(
    "/ready",
    response_model=ReadinessResponse,
    summary="Infrastructure readiness probe verifying DB connectivity, model registry, and shutdown state",
)
async def get_readiness(
    response: Response,
    container: AppContainer = Depends(get_container),
) -> ReadinessResponse:
    registered_cats = container.registry.list_categories()
    verified_count = len(container.verification_results)

    if container.startup_errors:
        registry_state = "unavailable" if verified_count == 0 else "degraded"
    elif verified_count >= len(registered_cats) and len(registered_cats) > 0:
        registry_state = "ok"
    else:
        # Lazy verification fallback if startup skipped registry verification
        verified_ok = 0
        for cat in registered_cats:
            try:
                container.registry.verify_category(cat)
                verified_ok += 1
            except Exception:
                pass
        verified_count = verified_ok
        if verified_ok == len(registered_cats) and len(registered_cats) > 0:
            registry_state = "ok"
        elif verified_ok > 0:
            registry_state = "degraded"
        else:
            registry_state = "unavailable"

    db_state = await _check_database_connectivity(container)
    shutting_down = container.worker_manager.is_shutting_down

    db_ready = db_state == "ok" or (
        db_state == "not_configured" and not container.require_database
    )
    is_ready = (
        container.is_ready
        and not shutting_down
        and db_ready
        and registry_state == "ok"
    )

    details: Dict[str, str] = {}
    if shutting_down:
        details["shutdown"] = "Service is draining and shutting down."
    if db_state == "unavailable":
        details["database"] = "Database connectivity check failed."
    elif db_state == "not_configured" and container.require_database:
        details["database"] = "Database configuration is required but missing."
    if registry_state != "ok":
        details["model_registry"] = "One or more category model artifacts are unverified."

    if not is_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status="ready" if is_ready else "not_ready",
        service=container.settings.APP_NAME,
        protocol=container.registry.active_protocol,
        dependencies=ReadinessDependenciesSchema(
            database=db_state,  # type: ignore[arg-type]
            model_registry=registry_state,  # type: ignore[arg-type]
            verified_categories=verified_count,
            registered_categories=len(registered_cats),
            worker_pool=WorkerPoolHealthSchema(
                active_workers=container.worker_manager.active_count,
                max_workers=container.worker_manager.max_workers,
                in_flight_requests=container.request_tracker.active_count,
                shutting_down=shutting_down,
            ),
        ),
        details=details or None,
    )
