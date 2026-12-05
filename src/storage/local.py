"""VisionInspect AI — Safe Local Filesystem Artifact Store.

Implements atomic temporary-file writes, UUID key generation, strict path traversal
and symlink containment, lazy directory initialization, and post-write SHA-256 verification.
"""

from __future__ import annotations

import datetime
import hashlib
import ntpath
import os
import re
import uuid
from pathlib import Path
from typing import Iterable, Optional

from src.core.config import Settings, get_settings
from src.storage.base import ArtifactStore
from src.storage.exceptions import (
    ArtifactAlreadyExistsError,
    ArtifactNotFoundError,
    InvalidStorageKeyError,
    StorageError,
    StorageIntegrityError,
    StorageValidationError,
)
from src.storage.models import ArtifactType, StoredArtifactMetadata

_CONTENT_TYPE_EXT = {
    "image/png": ".png",
    "image/jpeg": ".jpg",
    "image/jpg": ".jpg",
    "application/octet-stream": ".bin",
}
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9._/\-]+$")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class LocalFileArtifactStore(ArtifactStore):
    """Local filesystem artifact store anchored under `ARTIFACT_STORE_ROOT`.

    Note:
        Filesystem writes are NOT atomic with PostgreSQL database transactions.
        Callers persisting metadata inside an AsyncUnitOfWork must track returned
        `storage_key`s and invoke `cleanup_created(...)` if the DB commit fails.
    """

    def __init__(
        self,
        root_dir: Path,
        *,
        max_size_bytes: int = 15 * 1024 * 1024,
    ) -> None:
        if max_size_bytes < 1:
            raise StorageValidationError("max_size_bytes must be >= 1.")
        # Do not create directories at construction or import time.
        self._root_dir = Path(root_dir)
        self._max_size_bytes = int(max_size_bytes)

    @classmethod
    def from_settings(
        cls,
        settings: Optional[Settings] = None,
        *,
        project_root: Optional[Path] = None,
    ) -> LocalFileArtifactStore:
        cfg = settings if settings is not None else get_settings()
        base = (
            cfg.ARTIFACT_STORE_ROOT
            if cfg.ARTIFACT_STORE_ROOT.is_absolute() or project_root is None
            else (Path(project_root) / cfg.ARTIFACT_STORE_ROOT)
        )
        return cls(
            root_dir=base,
            max_size_bytes=cfg.max_upload_size_bytes,
        )

    @property
    def root_dir(self) -> Path:
        return self._root_dir

    def _resolve_safe_path(self, storage_key: str) -> Path:
        if not isinstance(storage_key, str) or not storage_key.strip():
            raise InvalidStorageKeyError("storage_key must be a non-empty string.")
        cleaned = storage_key.strip()
        if "\x00" in cleaned or "\\" in cleaned:
            raise InvalidStorageKeyError(
                "Invalid characters or backslash in storage_key."
            )
        if cleaned.startswith("/") or ntpath.splitdrive(cleaned)[0]:
            raise InvalidStorageKeyError(
                f"Absolute paths are forbidden for storage_key: {cleaned!r}."
            )
        if not _SAFE_KEY_RE.match(cleaned):
            raise InvalidStorageKeyError(
                f"Unsafe characters in storage_key: {cleaned!r}."
            )

        rel = Path(cleaned)
        if rel.is_absolute() or ".." in rel.parts or "." in rel.parts:
            raise InvalidStorageKeyError(
                f"Relative traversal is forbidden in storage_key: {cleaned!r}."
            )

        root_resolved = self._root_dir.resolve(strict=False)
        target_resolved = (root_resolved / rel).resolve(strict=False)
        if not target_resolved.is_relative_to(root_resolved) or target_resolved == root_resolved:
            raise InvalidStorageKeyError(
                f"Resolved artifact path escapes configured storage root: {cleaned!r}."
            )
        return target_resolved

    def _generate_storage_key(
        self,
        *,
        inspection_id: uuid.UUID,
        artifact_type: ArtifactType,
        content_type: str,
    ) -> str:
        ext = _CONTENT_TYPE_EXT.get(content_type.strip().lower(), ".bin")
        return f"{inspection_id}/{artifact_type.value}/{uuid.uuid4().hex}{ext}"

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
        if not isinstance(data, bytes) or len(data) == 0:
            raise StorageValidationError("Artifact data must be non-empty bytes.")
        if len(data) > self._max_size_bytes:
            raise StorageValidationError(
                f"Artifact size ({len(data)} B) exceeds limit ({self._max_size_bytes} B)."
            )
        if not isinstance(content_type, str) or "/" not in content_type.strip():
            raise StorageValidationError(f"Invalid content_type: {content_type!r}.")
        norm_ct = content_type.strip().lower()

        key = (
            storage_key
            if storage_key is not None
            else self._generate_storage_key(
                inspection_id=inspection_id,
                artifact_type=artifact_type,
                content_type=norm_ct,
            )
        )
        target = self._resolve_safe_path(key)
        if target.exists() and not overwrite:
            raise ArtifactAlreadyExistsError(
                f"Artifact already exists at key '{key}' and overwrite=False."
            )

        expected_sha = _sha256_bytes(data)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.parent / f".tmp-{uuid.uuid4().hex}"

        try:
            with open(tmp_path, "wb") as f:
                f.write(data)
                f.flush()
                os.fsync(f.fileno())

            written_bytes = tmp_path.read_bytes()
            if len(written_bytes) != len(data) or _sha256_bytes(written_bytes) != expected_sha:
                raise StorageIntegrityError(
                    f"Post-write verification failed before commit for '{key}'."
                )

            if target.exists() and not overwrite:
                raise ArtifactAlreadyExistsError(
                    f"Artifact appeared concurrently at key '{key}' and overwrite=False."
                )

            os.replace(tmp_path, target)

            persisted_sha = _sha256_bytes(target.read_bytes())
            if persisted_sha != expected_sha:
                raise StorageIntegrityError(
                    f"Post-replace SHA-256 verification failed for '{key}'."
                )
        except StorageError:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise
        except OSError as exc:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise StorageError(f"Filesystem error persisting '{key}': {exc}") from exc

        return StoredArtifactMetadata(
            artifact_type=artifact_type,
            storage_key=key,
            content_type=norm_ct,
            size_bytes=len(data),
            sha256=expected_sha,
            created_at=datetime.datetime.now(datetime.timezone.utc),
        )

    def retrieve_bytes(
        self,
        storage_key: str,
        *,
        expected_sha256: Optional[str] = None,
    ) -> bytes:
        target = self._resolve_safe_path(storage_key)
        if not target.is_file():
            raise ArtifactNotFoundError(f"Artifact not found for key '{storage_key}'.")
        try:
            content = target.read_bytes()
        except OSError as exc:
            raise StorageError(f"Failed to read artifact '{storage_key}': {exc}") from exc

        if expected_sha256 is not None:
            actual_sha = _sha256_bytes(content)
            if actual_sha != expected_sha256.strip().lower():
                raise StorageIntegrityError(
                    f"SHA-256 integrity mismatch reading '{storage_key}': "
                    f"expected {expected_sha256}, actual {actual_sha}."
                )
        return content

    def exists(self, storage_key: str) -> bool:
        target = self._resolve_safe_path(storage_key)
        return target.is_file()

    def delete(self, storage_key: str) -> bool:
        target = self._resolve_safe_path(storage_key)
        if not target.is_file():
            return False
        try:
            target.unlink()
            return True
        except OSError as exc:
            raise StorageError(f"Failed to delete artifact '{storage_key}': {exc}") from exc

    def cleanup_created(self, storage_keys: Iterable[str]) -> int:
        removed = 0
        for key in storage_keys:
            if self.delete(key):
                removed += 1
        return removed
