"""VisionInspect AI — Async Model Execution Repository."""

from __future__ import annotations

import uuid
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.exceptions import DatabaseError, DuplicateEntityError
from src.database.models.model_execution import ModelExecutionORM


class ModelExecutionRepository:
    """Async repository for `ModelExecutionORM` entities without implicit commits."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, execution: ModelExecutionORM) -> ModelExecutionORM:
        """Persists and flushes a PatchCore or U-Net execution record."""
        try:
            self._session.add(execution)
            await self._session.flush()
            return execution
        except IntegrityError as exc:
            raise DuplicateEntityError(
                f"Duplicate or invalid model execution for inspection '{execution.inspection_id}': {exc.orig}"
            ) from exc
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to persist model execution: {exc}") from exc

    async def get_by_id(self, execution_id: uuid.UUID) -> Optional[ModelExecutionORM]:
        stmt = select(ModelExecutionORM).where(ModelExecutionORM.id == execution_id)
        try:
            result = await self._session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to query model execution {execution_id}: {exc}") from exc

    async def list_for_inspection(self, inspection_id: uuid.UUID) -> List[ModelExecutionORM]:
        stmt = (
            select(ModelExecutionORM)
            .where(ModelExecutionORM.inspection_id == inspection_id)
            .order_by(ModelExecutionORM.model_type.asc())
        )
        try:
            result = await self._session.execute(stmt)
            return list(result.scalars().all())
        except SQLAlchemyError as exc:
            raise DatabaseError(
                f"Failed to list model executions for inspection {inspection_id}: {exc}"
            ) from exc
