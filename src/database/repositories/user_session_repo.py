"""VisionInspect AI — Async Server-Managed Session Repository."""

from __future__ import annotations

import datetime
import uuid
from typing import Optional

from sqlalchemy import select, update
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import joinedload

from src.database.exceptions import DatabaseError, DuplicateEntityError
from src.database.models.user_session import UserSessionORM


class UserSessionRepository:
    """Async repository for `UserSessionORM` persistence without implicit commits."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, user_session: UserSessionORM) -> UserSessionORM:
        """Adds and flushes a new UserSessionORM within the active transaction."""
        try:
            self._session.add(user_session)
            await self._session.flush()
            return user_session
        except IntegrityError as exc:
            raise DuplicateEntityError(
                "Session token uniqueness constraint violated."
            ) from exc
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to persist session record: {exc}") from exc

    async def get_active_by_token_hash(
        self, token_hash: str
    ) -> Optional[UserSessionORM]:
        """Fetches session with eager-loaded user for authentication check."""
        stmt = (
            select(UserSessionORM)
            .where(UserSessionORM.token_hash == token_hash)
            .options(joinedload(UserSessionORM.user))
        )
        try:
            result = await self._session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to lookup session: {exc}") from exc

    async def revoke_by_token_hash(
        self,
        token_hash: str,
        *,
        revoked_at: datetime.datetime,
    ) -> int:
        stmt = (
            update(UserSessionORM)
            .where(
                UserSessionORM.token_hash == token_hash,
                UserSessionORM.revoked_at.is_(None),
            )
            .values(revoked_at=revoked_at)
        )
        try:
            result = await self._session.execute(stmt)
            return int(result.rowcount or 0)
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to revoke session: {exc}") from exc

    async def revoke_all_for_user(
        self,
        user_id: uuid.UUID,
        *,
        revoked_at: datetime.datetime,
    ) -> int:
        stmt = (
            update(UserSessionORM)
            .where(
                UserSessionORM.user_id == user_id,
                UserSessionORM.revoked_at.is_(None),
            )
            .values(revoked_at=revoked_at)
        )
        try:
            result = await self._session.execute(stmt)
            return int(result.rowcount or 0)
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to revoke user sessions: {exc}") from exc
