"""VisionInspect AI — Authentication HTTP Routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Request, Response, status

from src.api.auth_security import sha256_hex
from src.api.dependencies import (
    get_auth_service,
    get_container,
    require_authenticated_user,
    require_authenticated_user_with_csrf,
)
from src.api.lifespan import AppContainer
from src.api.schemas.auth import (
    AuthSessionResponse,
    ForgotPasswordRequest,
    LoginRequest,
    LogoutResponse,
    RegisterRequest,
    ResetPasswordRequest,
)
from src.api.services.auth_service import AuthService, AuthenticatedContext

router = APIRouter(prefix="/auth", tags=["Authentication"])


def _client_ip(request: Request) -> str:
    if request.client and request.client.host:
        return str(request.client.host)
    return "unknown"


@router.post(
    "/register",
    response_model=AuthSessionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Self-service registration assigning least-privilege inspector role",
)
async def register_account(
    payload: RegisterRequest,
    request: Request,
    response: Response,
    service: AuthService = Depends(get_auth_service),
) -> AuthSessionResponse:
    dto, raw_session, raw_csrf, max_age = await service.register(
        payload,
        client_ip=_client_ip(request),
    )
    service.apply_session_cookies(
        response,
        raw_session_token=raw_session,
        raw_csrf_token=raw_csrf,
        cookie_max_age=max_age,
    )
    return dto


@router.post(
    "/login",
    response_model=AuthSessionResponse,
    status_code=status.HTTP_200_OK,
    summary="Authenticate user credentials and create server-managed HttpOnly session",
)
async def login_account(
    payload: LoginRequest,
    request: Request,
    response: Response,
    service: AuthService = Depends(get_auth_service),
) -> AuthSessionResponse:
    dto, raw_session, raw_csrf, max_age = await service.login(
        payload,
        client_ip=_client_ip(request),
    )
    service.apply_session_cookies(
        response,
        raw_session_token=raw_session,
        raw_csrf_token=raw_csrf,
        cookie_max_age=max_age,
    )
    return dto


@router.post(
    "/logout",
    response_model=LogoutResponse,
    status_code=status.HTTP_200_OK,
    summary="Invalidate current server session and clear authentication cookies",
)
async def logout_account(
    request: Request,
    response: Response,
    _auth: AuthenticatedContext = Depends(require_authenticated_user_with_csrf),
    container: AppContainer = Depends(get_container),
    service: AuthService = Depends(get_auth_service),
) -> LogoutResponse:
    raw_session = request.cookies.get(container.settings.AUTH_SESSION_COOKIE_NAME)
    await service.logout(raw_session)
    service.clear_session_cookies(response)
    return LogoutResponse()


@router.get(
    "/me",
    response_model=AuthSessionResponse,
    status_code=status.HTTP_200_OK,
    summary="Restore current authenticated session metadata",
)
async def get_current_session(
    request: Request,
    auth: AuthenticatedContext = Depends(require_authenticated_user),
    container: AppContainer = Depends(get_container),
) -> AuthSessionResponse:
    cookie_csrf = request.cookies.get(container.settings.AUTH_CSRF_COOKIE_NAME, "")
    if cookie_csrf and sha256_hex(cookie_csrf) == auth.session_csrf_hash:
        csrf_token = cookie_csrf
    else:
        # Never expose empty token if CSRF cookie was stripped; caller must still hold matching hash on mutations.
        csrf_token = ""
    return AuthSessionResponse(
        authenticated=True,
        user=auth.user,
        csrf_token=csrf_token,
        expires_at=auth.expires_at,
        remember_me=auth.remember_me,
    )


@router.post(
    "/forgot-password",
    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
    summary="Password recovery endpoint (fails safely when no email delivery provider is configured)",
)
async def forgot_password(
    payload: ForgotPasswordRequest,
    service: AuthService = Depends(get_auth_service),
) -> None:
    _ = payload
    service.ensure_password_reset_available()


@router.post(
    "/reset-password",
    status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
    summary="Password reset endpoint (fails safely when no email delivery provider is configured)",
)
async def reset_password(
    payload: ResetPasswordRequest,
    service: AuthService = Depends(get_auth_service),
) -> None:
    _ = payload
    service.ensure_password_reset_available()
