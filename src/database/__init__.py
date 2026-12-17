"""VisionInspect AI — Async SQLAlchemy Persistence Package."""

from .base import Base, utc_now
from .exceptions import (
    DatabaseDriverUnavailableError,
    DatabaseError,
    DatabaseNotConfiguredError,
    DuplicateEntityError,
    EntityNotFoundError,
    InvalidPaginationError,
    TransactionError,
)
from .models import (
    ALLOWED_USER_ROLES,
    ArtifactMetadataORM,
    DEFAULT_USER_ROLE,
    InspectionORM,
    ModelExecutionORM,
    QCDecisionORM,
    UserORM,
    UserSessionORM,
)
from .repositories import (
    ArtifactMetadataRepository,
    InspectionRepository,
    ModelExecutionRepository,
    QCDecisionRepository,
    UserRepository,
    UserSessionRepository,
)
from .session import DatabaseManager
from .unit_of_work import AsyncUnitOfWork

__all__ = [
    "ALLOWED_USER_ROLES",
    "ArtifactMetadataORM",
    "ArtifactMetadataRepository",
    "AsyncUnitOfWork",
    "Base",
    "DEFAULT_USER_ROLE",
    "DatabaseDriverUnavailableError",
    "DatabaseError",
    "DatabaseManager",
    "DatabaseNotConfiguredError",
    "DuplicateEntityError",
    "EntityNotFoundError",
    "InspectionORM",
    "InspectionRepository",
    "InvalidPaginationError",
    "ModelExecutionORM",
    "ModelExecutionRepository",
    "QCDecisionORM",
    "QCDecisionRepository",
    "TransactionError",
    "UserORM",
    "UserRepository",
    "UserSessionORM",
    "UserSessionRepository",
    "utc_now",
]
