"""Demo authentication route for the VisionInspect AI prototype."""

import hashlib
import hmac
import secrets
import time

from fastapi import APIRouter, HTTPException, status

from app.core.config import settings
from app.schemas.inspection import LoginRequest, LoginResponse

router = APIRouter(prefix="/auth", tags=["auth"])


def _issue_demo_token(email: str) -> str:
    payload = f"{email}:{int(time.time())}:{secrets.token_hex(8)}"
    sig = hmac.new(
        settings.DEMO_PASSWORD.encode("utf-8"),
        payload.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:24]
    return f"vi_demo_{sig}_{secrets.token_hex(8)}"


@router.post("/login", response_model=LoginResponse)
def login(credentials: LoginRequest) -> LoginResponse:
    """Validate demo inspector credentials without exposing secrets."""
    if not settings.DEMO_PASSWORD:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Demo authentication is not configured. Set DEMO_PASSWORD in backend/.env.",
        )

    email_ok = hmac.compare_digest(
        credentials.email.strip().lower(),
        settings.DEMO_USER_EMAIL.strip().lower(),
    )
    password_ok = hmac.compare_digest(credentials.password, settings.DEMO_PASSWORD)

    if not (email_ok and password_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )

    return LoginResponse(
        access_token=_issue_demo_token(settings.DEMO_USER_EMAIL),
        user_email=settings.DEMO_USER_EMAIL,
        user_name=settings.DEMO_USER_NAME,
        auth_mode="demo_prototype",
    )
