"""VisionInspect AI — Artifact Storage Domain Exceptions."""

from __future__ import annotations


class StorageError(Exception):
    """Base exception for artifact storage errors."""


class InvalidStorageKeyError(StorageError, ValueError):
    """Raised when a storage key uses absolute paths, traversal, or symlink escape."""


class StorageValidationError(StorageError, ValueError):
    """Raised when artifact bytes, size limits, or content metadata fail validation."""


class ArtifactAlreadyExistsError(StorageError, FileExistsError):
    """Raised when writing to an existing storage key with overwrite disabled."""


class ArtifactNotFoundError(StorageError, FileNotFoundError):
    """Raised when a requested storage key does not exist."""


class StorageIntegrityError(StorageError):
    """Raised when persisted artifact bytes fail SHA-256 verification."""
