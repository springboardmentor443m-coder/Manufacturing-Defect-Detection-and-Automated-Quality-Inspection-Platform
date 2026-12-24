"""VisionInspect AI — Async User Repository."""

from __future__ import annotations

import uuid
from typing import Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.exceptions import DatabaseError, DuplicateEntityError
from src.database.models.user import UserORM


class UserRepository:
    """Async repository for `UserORM` persistence without implicit commits."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, user: UserORM) -> UserORM:
        """Adds and flushes a new UserORM within the active transaction."""
        try:
            self._session.add(user)
            await self._session.flush()
            return user
        except IntegrityError as exc:
            raise DuplicateEntityError(
                "User account uniqueness constraint violated."
            ) from exc
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to persist user account: {exc}") from exc

    async def get_by_id(self, user_id: uuid.UUID) -> Optional[UserORM]:
        stmt = select(UserORM).where(UserORM.id == user_id)
        try:
            result = await self._session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to query user by id: {exc}") from exc

    async def get_by_email(self, normalized_email: str) -> Optional[UserORM]:
        stmt = select(UserORM).where(UserORM.email == normalized_email.strip().lower())
        try:
            result = await self._session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to query user by email: {exc}") from exc
