"""VisionInspect AI — Async Inspection Repository."""

from __future__ import annotations

import uuid
from typing import List, Optional, Tuple

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.database.exceptions import (
    DatabaseError,
    DuplicateEntityError,
    EntityNotFoundError,
    InvalidPaginationError,
)
from src.database.models.inspection import InspectionORM


class InspectionRepository:
    """Async repository for `InspectionORM` entities without implicit commits."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def create(self, inspection: InspectionORM) -> InspectionORM:
        """Adds and flushes a new InspectionORM instance inside the active transaction."""
        try:
            self._session.add(inspection)
            await self._session.flush()
            return inspection
        except IntegrityError as exc:
            raise DuplicateEntityError(
                f"Inspection integrity constraint violated: {exc.orig}"
            ) from exc
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to persist inspection: {exc}") from exc

    async def get_by_id(
        self,
        inspection_id: uuid.UUID,
        *,
        include_relations: bool = False,
    ) -> Optional[InspectionORM]:
        """Retrieves an inspection by UUID, optionally eager-loading children cleanly."""
        stmt = select(InspectionORM).where(InspectionORM.id == inspection_id)
        if include_relations:
            stmt = stmt.options(
                selectinload(InspectionORM.model_executions),
                selectinload(InspectionORM.qc_decisions),
                selectinload(InspectionORM.artifacts),
            )
        try:
            result = await self._session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to query inspection {inspection_id}: {exc}") from exc

    async def get_by_id_or_raise(
        self,
        inspection_id: uuid.UUID,
        *,
        include_relations: bool = False,
    ) -> InspectionORM:
        record = await self.get_by_id(inspection_id, include_relations=include_relations)
        if record is None:
            raise EntityNotFoundError(f"Inspection '{inspection_id}' was not found.")
        return record

    async def list_inspections(
        self,
        *,
        category: Optional[str] = None,
        lifecycle_status: Optional[str] = None,
        offset: int = 0,
        limit: int = 20,
        include_relations: bool = False,
    ) -> Tuple[List[InspectionORM], int]:
        """Returns paginated inspections ordered newest-first alongside total match count."""
        if offset < 0:
            raise InvalidPaginationError(f"offset must be >= 0, got {offset}.")
        if limit < 1 or limit > 100:
            raise InvalidPaginationError(f"limit must lie in [1, 100], got {limit}.")

        filters = []
        if category is not None:
            filters.append(InspectionORM.category == category.strip().lower())
        if lifecycle_status is not None:
            filters.append(InspectionORM.lifecycle_status == lifecycle_status.strip().upper())

        count_stmt = select(func.count()).select_from(InspectionORM)
        data_stmt = (
            select(InspectionORM)
            .order_by(InspectionORM.created_at.desc())
            .offset(offset)
            .limit(limit)
        )
        if filters:
            count_stmt = count_stmt.where(*filters)
            data_stmt = data_stmt.where(*filters)

        if include_relations:
            data_stmt = data_stmt.options(
                selectinload(InspectionORM.model_executions),
                selectinload(InspectionORM.qc_decisions),
                selectinload(InspectionORM.artifacts),
            )

        try:
            total_res = await self._session.execute(count_stmt)
            total = int(total_res.scalar_one())
            rows_res = await self._session.execute(data_stmt)
            items = list(rows_res.scalars().all())
            return items, total
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to list inspections: {exc}") from exc
