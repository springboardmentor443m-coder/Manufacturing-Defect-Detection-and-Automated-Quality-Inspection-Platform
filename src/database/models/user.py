"""VisionInspect AI — UserORM Entity for Authentication & Least-Privilege RBAC."""

from __future__ import annotations

import datetime
import uuid
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import Boolean, CheckConstraint, DateTime, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.base import Base, utc_now

if TYPE_CHECKING:
    from .user_session import UserSessionORM

ALLOWED_USER_ROLES: tuple[str, ...] = ("inspector", "qa_lead", "admin")
DEFAULT_USER_ROLE: str = "inspector"


class UserORM(Base):
    """Registered platform user with Argon2id password hash and least-privilege role."""

    __tablename__ = "users"
    __table_args__ = (
        CheckConstraint(
            "role IN ('inspector', 'qa_lead', 'admin')",
            name="valid_role",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), nullable=False, unique=True)
    password_hash: Mapped[str] = mapped_column(String(512), nullable=False)
    role: Mapped[str] = mapped_column(
        String(32), nullable=False, default=DEFAULT_USER_ROLE
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=True, index=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )
    updated_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        onupdate=utc_now,
    )
    last_login_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    sessions: Mapped[List[UserSessionORM]] = relationship(
        back_populates="user",
        cascade="all, delete-orphan",
        lazy="raise",
    )
