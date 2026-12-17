"""VisionInspect AI — Authentication Request and Response Schemas (Pydantic v2)."""

from __future__ import annotations

import datetime
import uuid
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.api.auth_security import validate_email_format, validate_password_policy


class RegisterRequest(BaseModel):
    """Self-service account registration payload; rejects privileged or extra fields."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=10, max_length=128)
    confirm_password: str = Field(..., min_length=10, max_length=128)

    @field_validator("full_name")
    @classmethod
    def _clean_full_name(cls, value: str) -> str:
        cleaned = " ".join(value.strip().split())
        if len(cleaned) < 2:
            raise ValueError("Full name must contain at least 2 non-whitespace characters.")
        return cleaned

    @field_validator("email")
    @classmethod
    def _clean_email(cls, value: str) -> str:
        return validate_email_format(value)

    @model_validator(mode="after")
    def _validate_passwords(self) -> RegisterRequest:
        violations = validate_password_policy(self.password)
        if violations:
            raise ValueError(" ".join(violations))
        if self.password != self.confirm_password:
            raise ValueError("Password and confirmation password must match.")
        return self


class LoginRequest(BaseModel):
    """Email/password authentication payload."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    email: str = Field(..., min_length=3, max_length=255)
    password: str = Field(..., min_length=1, max_length=128)
    remember_me: bool = False

    @field_validator("email")
    @classmethod
    def _clean_email(cls, value: str) -> str:
        return validate_email_format(value)


class ForgotPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    email: str = Field(..., min_length=3, max_length=255)


class ResetPasswordRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    token: str = Field(..., min_length=1, max_length=512)
    new_password: str = Field(..., min_length=10, max_length=128)
    confirm_password: str = Field(..., min_length=10, max_length=128)


class UserProfileSchema(BaseModel):
    """Public user DTO; never exposes password_hash."""

    model_config = ConfigDict(extra="forbid")

    id: uuid.UUID
    full_name: str
    email: str
    role: str
    is_active: bool
    created_at: datetime.datetime
    last_login_at: Optional[datetime.datetime] = None


class AuthSessionResponse(BaseModel):
    """Authenticated session response paired with HttpOnly session cookie."""

    model_config = ConfigDict(extra="forbid")

    authenticated: bool = True
    user: UserProfileSchema
    csrf_token: str
    expires_at: datetime.datetime
    remember_me: bool


class LogoutResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["logged_out"] = "logged_out"
