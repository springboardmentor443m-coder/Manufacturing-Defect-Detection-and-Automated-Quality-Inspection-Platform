"""Shared test helpers for authenticating TestClient / AsyncClient via /auth/register."""

from __future__ import annotations

import datetime
import uuid
from typing import Any

from fastapi.testclient import TestClient

from src.api.services.auth_service import AuthenticatedContext
from src.api.schemas.auth import UserProfileSchema


def authenticate_sync_client(
    client: TestClient,
    *,
    email: str | None = None,
    password: str = "Inspector!Pass2026",
    full_name: str = "Test Inspector",
) -> str:
    """Registers a unique inspector user and attaches CSRF + session cookies to client."""
    chosen_email = email or f"inspector-{uuid.uuid4().hex[:10]}@visioninspect.local"
    resp = client.post(
        "/auth/register",
        json={
            "full_name": full_name,
            "email": chosen_email,
            "password": password,
            "confirm_password": password,
        },
    )
    assert resp.status_code == 201, f"Auth bootstrap failed: {resp.status_code} {resp.text}"
    csrf = resp.json()["csrf_token"]
    client.headers["X-CSRF-Token"] = csrf
    return csrf


async def authenticate_async_client(
    client: Any,
    *,
    email: str | None = None,
    password: str = "Inspector!Pass2026",
    full_name: str = "Async Test Inspector",
) -> str:
    """Async counterpart authenticating httpx.AsyncClient with session cookies + CSRF header."""
    chosen_email = email or f"async-insp-{uuid.uuid4().hex[:10]}@visioninspect.local"
    resp = await client.post(
        "/auth/register",
        json={
            "full_name": full_name,
            "email": chosen_email,
            "password": password,
            "confirm_password": password,
        },
    )
    assert resp.status_code == 201, f"Async auth bootstrap failed: {resp.status_code} {resp.text}"
    csrf = resp.json()["csrf_token"]
    client.headers["X-CSRF-Token"] = csrf
    return csrf


def fake_authenticated_context() -> AuthenticatedContext:
    """Synthetic AuthenticatedContext ONLY for unit tests overriding auth without DB."""
    now = datetime.datetime.now(datetime.timezone.utc)
    return AuthenticatedContext(
        user=UserProfileSchema(
            id=uuid.uuid4(),
            full_name="Mocked Inspector",
            email="mock@visioninspect.local",
            role="inspector",
            is_active=True,
            created_at=now,
            last_login_at=now,
        ),
        session_id=str(uuid.uuid4()),
        session_csrf_hash="0" * 64,
        expires_at=now + datetime.timedelta(hours=1),
        remember_me=False,
    )
