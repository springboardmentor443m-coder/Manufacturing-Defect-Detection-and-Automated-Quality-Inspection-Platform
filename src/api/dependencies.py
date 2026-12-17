"""VisionInspect AI — FastAPI Request & Authorization Dependency Providers."""

from __future__ import annotations

from typing import Callable

from fastapi import Depends, HTTPException, Request, status

from src.api.auth_security import constant_time_equals, sha256_hex
from src.api.exceptions import APIServiceError
from src.api.lifespan import AppContainer
from src.api.services import (
    AnalyticsService,
    ArtifactRetrievalService,
    AuthService,
    AuthenticatedContext,
    InspectionApplicationService,
    ModelsCatalogService,
)


def get_container(request: Request) -> AppContainer:
    """Returns initialized runtime container from `app.state`."""
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application runtime container is not initialized.",
        )
    return container


def get_auth_service(
    container: AppContainer = Depends(get_container),
) -> AuthService:
    return AuthService(
        settings=container.settings,
        session_factory=container.session_factory,
        rate_limiter=container.rate_limiter,
    )


async def require_authenticated_user(
    request: Request,
    container: AppContainer = Depends(get_container),
    auth_service: AuthService = Depends(get_auth_service),
) -> AuthenticatedContext:
    """Authenticates the caller strictly via server-managed HttpOnly session cookie."""
    cookie_name = container.settings.AUTH_SESSION_COOKIE_NAME
    raw_token = request.cookies.get(cookie_name)
    if not raw_token:
        raise APIServiceError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="ERR_AUTHENTICATION_REQUIRED",
            message="Authentication required. Sign in to access this resource.",
        )
    ctx = await auth_service.authenticate_session(raw_token)
    if ctx is None:
        raise APIServiceError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="ERR_SESSION_INVALID_OR_EXPIRED",
            message="Session is invalid or has expired. Please sign in again.",
        )
    return ctx


async def require_authenticated_user_with_csrf(
    request: Request,
    auth_ctx: AuthenticatedContext = Depends(require_authenticated_user),
    container: AppContainer = Depends(get_container),
) -> AuthenticatedContext:
    """Enforces CSRF double-submit + session-bound verification on unsafe requests."""
    header_token = request.headers.get("X-CSRF-Token", "").strip()
    cookie_csrf = request.cookies.get(container.settings.AUTH_CSRF_COOKIE_NAME, "").strip()

    if not header_token:
        raise APIServiceError(
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="ERR_CSRF_FAILED",
            message="Missing CSRF verification token.",
        )
    if cookie_csrf and not constant_time_equals(cookie_csrf, header_token):
        raise APIServiceError(
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="ERR_CSRF_FAILED",
            message="CSRF token mismatch.",
        )
    if not constant_time_equals(sha256_hex(header_token), auth_ctx.session_csrf_hash):
        raise APIServiceError(
            status_code=status.HTTP_403_FORBIDDEN,
            error_code="ERR_CSRF_FAILED",
            message="CSRF token invalid for active session.",
        )
    return auth_ctx


def require_roles(*allowed_roles: str) -> Callable[..., AuthenticatedContext]:
    """Dependency factory verifying the authenticated user holds an authorized role."""
    allowed = frozenset(allowed_roles)

    async def _check_role(
        auth_ctx: AuthenticatedContext = Depends(require_authenticated_user),
    ) -> AuthenticatedContext:
        if auth_ctx.user.role not in allowed:
            raise APIServiceError(
                status_code=status.HTTP_403_FORBIDDEN,
                error_code="ERR_FORBIDDEN",
                message="You do not have permission to perform this action.",
            )
        return auth_ctx

    return _check_role


def get_inspection_service(
    container: AppContainer = Depends(get_container),
) -> InspectionApplicationService:
    return InspectionApplicationService(
        settings=container.settings,
        registry=container.registry,
        dispatcher=container.dispatcher,
        postprocessor=container.postprocessor,
        visualizer=container.visualizer,
        qc_engine=container.qc_engine,
        artifact_store=container.artifact_store,
        session_factory=container.session_factory,
        worker_manager=container.worker_manager,
        request_tracker=container.request_tracker,
    )


def get_artifact_service(
    container: AppContainer = Depends(get_container),
) -> ArtifactRetrievalService:
    return ArtifactRetrievalService(
        artifact_store=container.artifact_store,
        session_factory=container.session_factory,
    )


def get_analytics_service(
    container: AppContainer = Depends(get_container),
) -> AnalyticsService:
    return AnalyticsService(
        registry=container.registry,
        session_factory=container.session_factory,
    )


def get_models_service(
    container: AppContainer = Depends(get_container),
) -> ModelsCatalogService:
    return ModelsCatalogService(registry=container.registry)
