"""VisionInspect AI — Async Quality Control Decision Repository."""

from __future__ import annotations

import uuid
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.exceptions import DatabaseError, DuplicateEntityError
from src.database.models.qc_decision import QCDecisionORM


class QCDecisionRepository:
    """Async repository for `QCDecisionORM` audit records without implicit commits."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, decision: QCDecisionORM) -> QCDecisionORM:
        """Persists and flushes a QC decision record."""
        try:
            self._session.add(decision)
            await self._session.flush()
            return decision
        except IntegrityError as exc:
            raise DuplicateEntityError(
                f"QC decision integrity error for inspection '{decision.inspection_id}': {exc.orig}"
            ) from exc
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to persist QC decision: {exc}") from exc

    async def get_latest_for_inspection(
        self, inspection_id: uuid.UUID
    ) -> Optional[QCDecisionORM]:
        stmt = (
            select(QCDecisionORM)
            .where(QCDecisionORM.inspection_id == inspection_id)
            .order_by(QCDecisionORM.decided_at.desc())
            .limit(1)
        )
        try:
            result = await self._session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            raise DatabaseError(
                f"Failed to query latest QC decision for inspection {inspection_id}: {exc}"
            ) from exc

    async def list_for_inspection(self, inspection_id: uuid.UUID) -> List[QCDecisionORM]:
        stmt = (
            select(QCDecisionORM)
            .where(QCDecisionORM.inspection_id == inspection_id)
            .order_by(QCDecisionORM.decided_at.desc())
        )
        try:
            result = await self._session.execute(stmt)
            return list(result.scalars().all())
        except SQLAlchemyError as exc:
            raise DatabaseError(
                f"Failed to list QC decisions for inspection {inspection_id}: {exc}"
            ) from exc
