"""VisionInspect AI — Database & Persistence Exceptions."""

from __future__ import annotations


class DatabaseError(Exception):
    """Base exception for database configuration, session, and repository failures."""


class DatabaseNotConfiguredError(DatabaseError, RuntimeError):
    """Raised when database functionality is invoked without DATABASE_URL configured."""


class DatabaseDriverUnavailableError(DatabaseError, ImportError):
    """Raised when the required async PostgreSQL driver (asyncpg) is not installed."""


class EntityNotFoundError(DatabaseError, LookupError):
    """Raised when a requested entity ID does not exist in persistence."""


class InvalidPaginationError(DatabaseError, ValueError):
    """Raised when pagination offset or limit arguments fall outside valid bounds."""


class DuplicateEntityError(DatabaseError, ValueError):
    """Raised when inserting a record violates a unique persistence constraint."""


class TransactionError(DatabaseError, RuntimeError):
    """Raised on invalid Unit-of-Work lifecycle or transaction boundary errors."""
