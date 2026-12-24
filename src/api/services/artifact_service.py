"""VisionInspect AI — Inspection Visual Artifact Retrieval Service."""

from __future__ import annotations

import uuid
from typing import Any, Callable, Optional, Tuple

from src.database.exceptions import DatabaseNotConfiguredError
from src.database.unit_of_work import AsyncUnitOfWork
from src.storage import ArtifactNotFoundError, ArtifactStore, ArtifactType

DEFAULT_OVERLAY_PRIORITY: Tuple[ArtifactType, ...] = (
    ArtifactType.COMPOSITE_VISUALIZATION,
    ArtifactType.UNET_BBOX_OVERLAY,
    ArtifactType.PATCHCORE_HEATMAP,
    ArtifactType.UNET_PROBABILITY_MAP,
    ArtifactType.UNET_BINARY_MASK,
    ArtifactType.ORIGINAL_IMAGE,
)


class ArtifactRetrievalService:
    """Retrieves persisted inspection visual artifacts safely by inspection association."""

    def __init__(
        self,
        *,
        artifact_store: ArtifactStore,
        session_factory: Optional[Callable[[], Any]],
    ) -> None:
        self._store = artifact_store
        self._session_factory = session_factory

    def _require_session_factory(self) -> Callable[[], Any]:
        if self._session_factory is None:
            raise DatabaseNotConfiguredError(
                "DATABASE_URL is not configured; artifact lookup requires persistence."
            )
        return self._session_factory

    async def get_inspection_artifact(
        self,
        *,
        inspection_id: uuid.UUID,
        artifact_type: Optional[ArtifactType] = None,
    ) -> Tuple[bytes, str, str, str]:
        """Returns `(bytes, content_type, sha256, artifact_type)` verifying ownership and SHA-256."""
        session_factory = self._require_session_factory()
        async with AsyncUnitOfWork(session_factory) as uow:
            await uow.inspections.get_by_id_or_raise(inspection_id, include_relations=False)
            records = await uow.artifacts.list_for_inspection(inspection_id)

        if not records:
            raise ArtifactNotFoundError(
                f"No stored artifacts exist for inspection '{inspection_id}'."
            )

        by_type = {rec.artifact_type: rec for rec in records}
        selected = None
        if artifact_type is not None:
            selected = by_type.get(artifact_type.value)
        else:
            for candidate_type in DEFAULT_OVERLAY_PRIORITY:
                if candidate_type.value in by_type:
                    selected = by_type[candidate_type.value]
                    break

        if selected is None:
            raise ArtifactNotFoundError(
                f"Requested artifact type was not persisted for inspection '{inspection_id}'."
            )

        content = self._store.retrieve_bytes(
            selected.storage_key,
            expected_sha256=selected.sha256,
        )
        return content, selected.content_type, selected.sha256, selected.artifact_type
