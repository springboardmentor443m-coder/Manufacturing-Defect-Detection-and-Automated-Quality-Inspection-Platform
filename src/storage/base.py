"""VisionInspect AI — Abstract Artifact Storage Contract."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from typing import Iterable, Optional

from src.storage.models import ArtifactType, StoredArtifactMetadata


class ArtifactStore(ABC):
    """Backend-agnostic binary artifact storage contract."""

    @abstractmethod
    def store_bytes(
        self,
        *,
        inspection_id: uuid.UUID,
        artifact_type: ArtifactType,
        data: bytes,
        content_type: str = "image/png",
        storage_key: Optional[str] = None,
        overwrite: bool = False,
    ) -> StoredArtifactMetadata:
        """Validates, writes atomically, verifies SHA-256, and returns artifact metadata."""

    @abstractmethod
    def retrieve_bytes(
        self,
        storage_key: str,
        *,
        expected_sha256: Optional[str] = None,
    ) -> bytes:
        """Retrieves artifact bytes and verifies integrity if expected_sha256 is supplied."""

    @abstractmethod
    def exists(self, storage_key: str) -> bool:
        """Returns True if an artifact exists safely within the store."""

    @abstractmethod
    def delete(self, storage_key: str) -> bool:
        """Explicitly deletes a stored artifact, returning True if a file was removed."""

    @abstractmethod
    def cleanup_created(self, storage_keys: Iterable[str]) -> int:
        """Best-effort cleanup for newly written keys when an upstream DB transaction fails."""
