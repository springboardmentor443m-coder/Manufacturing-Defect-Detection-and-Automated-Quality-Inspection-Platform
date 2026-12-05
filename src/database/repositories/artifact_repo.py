"""VisionInspect AI — Async Artifact Metadata Repository."""

from __future__ import annotations

import uuid
from typing import List, Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from src.database.exceptions import DatabaseError, DuplicateEntityError
from src.database.models.artifact_metadata import ArtifactMetadataORM


class ArtifactMetadataRepository:
    """Async repository for out-of-DB `ArtifactMetadataORM` references."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def register(self, metadata: ArtifactMetadataORM) -> ArtifactMetadataORM:
        """Registers and flushes an external artifact reference."""
        try:
            self._session.add(metadata)
            await self._session.flush()
            return metadata
        except IntegrityError as exc:
            raise DuplicateEntityError(
                f"Duplicate artifact registration ({metadata.artifact_type} / {metadata.storage_key}): {exc.orig}"
            ) from exc
        except SQLAlchemyError as exc:
            raise DatabaseError(f"Failed to register artifact metadata: {exc}") from exc

    async def get_by_id(self, artifact_id: uuid.UUID) -> Optional[ArtifactMetadataORM]:
        stmt = select(ArtifactMetadataORM).where(ArtifactMetadataORM.id == artifact_id)
        try:
            result = await self._session.execute(stmt)
            return result.scalar_one_or_none()
        except SQLAlchemyError as exc:
            raise DatabaseError(
                f"Failed to query artifact metadata {artifact_id}: {exc}"
            ) from exc

    async def list_for_inspection(
        self, inspection_id: uuid.UUID
    ) -> List[ArtifactMetadataORM]:
        stmt = (
            select(ArtifactMetadataORM)
            .where(ArtifactMetadataORM.inspection_id == inspection_id)
            .order_by(ArtifactMetadataORM.created_at.asc(), ArtifactMetadataORM.artifact_type.asc())
        )
        try:
            result = await self._session.execute(stmt)
            return list(result.scalars().all())
        except SQLAlchemyError as exc:
            raise DatabaseError(
                f"Failed to list artifacts for inspection {inspection_id}: {exc}"
            ) from exc
