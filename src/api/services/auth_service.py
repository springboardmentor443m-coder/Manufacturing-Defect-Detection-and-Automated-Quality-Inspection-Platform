"""VisionInspect AI — Server-Managed Authentication & Session Service."""

from __future__ import annotations

import datetime
import logging
from dataclasses import dataclass
from typing import Any, Callable, Optional, Tuple

from fastapi import Response, status

from src.api.auth_security import (
    AuthRateLimiter,
    generate_csrf_token,
    generate_session_token,
    hash_password,
    needs_rehash,
    normalize_email,
    sha256_hex,
    verify_dummy_password,
    verify_password,
)
from src.api.exceptions import APIServiceError
from src.api.schemas.auth import (
    AuthSessionResponse,
    LoginRequest,
    RegisterRequest,
    UserProfileSchema,
)
from src.core.config import Settings
from src.database.base import utc_now
from src.database.exceptions import DatabaseNotConfiguredError, DuplicateEntityError
from src.database.models import DEFAULT_USER_ROLE, UserORM, UserSessionORM
from src.database.unit_of_work import AsyncUnitOfWork

logger = logging.getLogger("visioninspect.api.auth")


def _as_utc(dt: datetime.datetime) -> datetime.datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


def _user_to_schema(user: UserORM) -> UserProfileSchema:
    return UserProfileSchema(
        id=user.id,
        full_name=user.full_name,
        email=user.email,
        role=user.role,
        is_active=bool(user.is_active),
        created_at=_as_utc(user.created_at),
        last_login_at=_as_utc(user.last_login_at) if user.last_login_at else None,
    )


@dataclass
class AuthenticatedContext:
    """Verified authenticated principal + active session context for request authorization."""

    user: UserProfileSchema
    session_id: str
    session_csrf_hash: str
    expires_at: datetime.datetime
    remember_me: bool


class AuthService:
    """Handles self-service registration, login, session verification, and logout."""

    def __init__(
        self,
        *,
        settings: Settings,
        session_factory: Optional[Callable[[], Any]],
        rate_limiter: AuthRateLimiter,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._rate_limiter = rate_limiter

    def _require_db(self) -> Callable[[], Any]:
        if self._session_factory is None:
            raise DatabaseNotConfiguredError(
                "DATABASE_URL is not configured; authentication requires PostgreSQL persistence."
            )
        return self._session_factory

    def _compute_expiry(self, remember_me: bool) -> Tuple[datetime.datetime, Optional[int]]:
        now = utc_now()
        if remember_me:
            delta = datetime.timedelta(days=int(self._settings.AUTH_REMEMBER_ME_DAYS))
            return now + delta, int(delta.total_seconds())
        delta = datetime.timedelta(minutes=int(self._settings.AUTH_SESSION_TTL_MINUTES))
        # Browser session cookie when remember_me is disabled; DB strictly enforces TTL.
        return now + delta, None

    def apply_session_cookies(
        self,
        response: Response,
        *,
        raw_session_token: str,
        raw_csrf_token: str,
        cookie_max_age: Optional[int],
    ) -> None:
        secure = self._settings.effective_auth_cookie_secure
        samesite = self._settings.AUTH_COOKIE_SAMESITE
        response.set_cookie(
            key=self._settings.AUTH_SESSION_COOKIE_NAME,
            value=raw_session_token,
            max_age=cookie_max_age,
            httponly=True,
            secure=secure,
            samesite=samesite,
            path="/",
        )
        response.set_cookie(
            key=self._settings.AUTH_CSRF_COOKIE_NAME,
            value=raw_csrf_token,
            max_age=cookie_max_age,
            httponly=False,
            secure=secure,
            samesite=samesite,
            path="/",
        )

    def clear_session_cookies(self, response: Response) -> None:
        secure = self._settings.effective_auth_cookie_secure
        samesite = self._settings.AUTH_COOKIE_SAMESITE
        response.delete_cookie(
            key=self._settings.AUTH_SESSION_COOKIE_NAME,
            path="/",
            secure=secure,
            samesite=samesite,
        )
        response.delete_cookie(
            key=self._settings.AUTH_CSRF_COOKIE_NAME,
            path="/",
            secure=secure,
            samesite=samesite,
        )

    def _enforce_rate_limit(
        self,
        *,
        bucket_key: str,
        max_attempts: int,
        window_sec: int,
    ) -> None:
        allowed, retry_after = self._rate_limiter.check_and_consume(
            bucket_key,
            max_attempts=max_attempts,
            window_sec=window_sec,
        )
        if not allowed:
            raise APIServiceError(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                error_code="ERR_RATE_LIMIT_EXCEEDED",
                message="Too many authentication attempts. Please wait before trying again.",
                details={"retry_after_seconds": retry_after},
                headers={"Retry-After": str(retry_after)},
            )

    async def register(
        self,
        payload: RegisterRequest,
        *,
        client_ip: str,
    ) -> Tuple[AuthSessionResponse, str, str, Optional[int]]:
        self._enforce_rate_limit(
            bucket_key=f"register:ip:{client_ip}",
            max_attempts=self._settings.AUTH_REGISTER_RATE_LIMIT_MAX,
            window_sec=self._settings.AUTH_REGISTER_RATE_LIMIT_WINDOW_SEC,
        )
        session_factory = self._require_db()
        normalized_email = normalize_email(payload.email)
        pw_hash = hash_password(payload.password)

        raw_session = generate_session_token()
        raw_csrf = generate_csrf_token()
        expires_at, cookie_max_age = self._compute_expiry(remember_me=False)
        now = utc_now()

        async with AsyncUnitOfWork(session_factory) as uow:
            existing = await uow.users.get_by_email(normalized_email)
            if existing is not None:
                raise APIServiceError(
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="ERR_ACCOUNT_ALREADY_EXISTS",
                    message="An account with this email address already exists.",
                )

            user = UserORM(
                full_name=payload.full_name,
                email=normalized_email,
                password_hash=pw_hash,
                role=DEFAULT_USER_ROLE,  # Least-privilege role only; ignores any client assumption
                is_active=True,
                created_at=now,
                updated_at=now,
                last_login_at=now,
            )
            try:
                await uow.users.create(user)
            except DuplicateEntityError as exc:
                raise APIServiceError(
                    status_code=status.HTTP_409_CONFLICT,
                    error_code="ERR_ACCOUNT_ALREADY_EXISTS",
                    message="An account with this email address already exists.",
                ) from exc

            sess = UserSessionORM(
                user_id=user.id,
                token_hash=sha256_hex(raw_session),
                csrf_token_hash=sha256_hex(raw_csrf),
                remember_me=False,
                created_at=now,
                expires_at=expires_at,
                last_seen_at=now,
            )
            await uow.user_sessions.create(sess)
            await uow.commit()

        logger.info("Registered new inspector user_id=%s", user.id)
        dto = AuthSessionResponse(
            authenticated=True,
            user=_user_to_schema(user),
            csrf_token=raw_csrf,
            expires_at=_as_utc(expires_at),
            remember_me=False,
        )
        return dto, raw_session, raw_csrf, cookie_max_age

    async def login(
        self,
        payload: LoginRequest,
        *,
        client_ip: str,
    ) -> Tuple[AuthSessionResponse, str, str, Optional[int]]:
        normalized_email = normalize_email(payload.email)
        self._enforce_rate_limit(
            bucket_key=f"login:ip:{client_ip}",
            max_attempts=self._settings.AUTH_LOGIN_RATE_LIMIT_MAX,
            window_sec=self._settings.AUTH_LOGIN_RATE_LIMIT_WINDOW_SEC,
        )
        self._enforce_rate_limit(
            bucket_key=f"login:acct:{client_ip}:{sha256_hex(normalized_email)[:16]}",
            max_attempts=self._settings.AUTH_LOGIN_RATE_LIMIT_MAX,
            window_sec=self._settings.AUTH_LOGIN_RATE_LIMIT_WINDOW_SEC,
        )
        session_factory = self._require_db()

        raw_session = generate_session_token()
        raw_csrf = generate_csrf_token()
        expires_at, cookie_max_age = self._compute_expiry(remember_me=payload.remember_me)
        now = utc_now()

        invalid_exc = APIServiceError(
            status_code=status.HTTP_401_UNAUTHORIZED,
            error_code="ERR_INVALID_CREDENTIALS",
            message="Invalid email or password.",
        )

        async with AsyncUnitOfWork(session_factory) as uow:
            user = await uow.users.get_by_email(normalized_email)
            if user is None:
                verify_dummy_password(payload.password)
                raise invalid_exc

            password_ok = verify_password(payload.password, user.password_hash)
            if not password_ok or not user.is_active:
                # Generic error avoids enumerating disabled vs bad-password accounts.
                raise invalid_exc

            if needs_rehash(user.password_hash):
                user.password_hash = hash_password(payload.password)
            user.last_login_at = now
            user.updated_at = now

            sess = UserSessionORM(
                user_id=user.id,
                token_hash=sha256_hex(raw_session),
                csrf_token_hash=sha256_hex(raw_csrf),
                remember_me=bool(payload.remember_me),
                created_at=now,
                expires_at=expires_at,
                last_seen_at=now,
            )
            await uow.user_sessions.create(sess)
            await uow.commit()

        logger.info("Authenticated session created for user_id=%s", user.id)
        dto = AuthSessionResponse(
            authenticated=True,
            user=_user_to_schema(user),
            csrf_token=raw_csrf,
            expires_at=_as_utc(expires_at),
            remember_me=bool(payload.remember_me),
        )
        return dto, raw_session, raw_csrf, cookie_max_age

    async def authenticate_session(
        self,
        raw_session_token: Optional[str],
    ) -> Optional[AuthenticatedContext]:
        if not raw_session_token or len(raw_session_token) < 16:
            return None
        session_factory = self._require_db()
        token_digest = sha256_hex(raw_session_token)
        now = utc_now()

        async with AsyncUnitOfWork(session_factory) as uow:
            sess = await uow.user_sessions.get_active_by_token_hash(token_digest)
            if sess is None:
                return None
            if sess.revoked_at is not None:
                return None
            if _as_utc(sess.expires_at) <= now:
                return None
            if sess.user is None or not sess.user.is_active:
                return None

            sess.last_seen_at = now
            ctx = AuthenticatedContext(
                user=_user_to_schema(sess.user),
                session_id=str(sess.id),
                session_csrf_hash=sess.csrf_token_hash,
                expires_at=_as_utc(sess.expires_at),
                remember_me=bool(sess.remember_me),
            )
            await uow.commit()
            return ctx

    async def logout(self, raw_session_token: Optional[str]) -> None:
        if not raw_session_token:
            return
        session_factory = self._require_db()
        token_digest = sha256_hex(raw_session_token)
        now = utc_now()
        async with AsyncUnitOfWork(session_factory) as uow:
            await uow.user_sessions.revoke_by_token_hash(token_digest, revoked_at=now)
            await uow.commit()

    def ensure_password_reset_available(self) -> None:
        if not self._settings.PASSWORD_RESET_DELIVERY_CONFIGURED:
            raise APIServiceError(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                error_code="ERR_PASSWORD_RESET_UNAVAILABLE",
                message=(
                    "Self-service password recovery is currently unavailable because no "
                    "secure email/token delivery provider is configured. Please contact an administrator."
                ),
            )
        raise APIServiceError(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="ERR_PASSWORD_RESET_UNAVAILABLE",
            message="Password recovery provider is not implemented in this deployment.",
        )
