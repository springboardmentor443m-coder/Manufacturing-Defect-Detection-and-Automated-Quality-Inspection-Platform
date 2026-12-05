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
    ArtifactMetadataORM,
    InspectionORM,
    ModelExecutionORM,
    QCDecisionORM,
)
from .repositories import (
    ArtifactMetadataRepository,
    InspectionRepository,
    ModelExecutionRepository,
    QCDecisionRepository,
)
from .session import DatabaseManager
from .unit_of_work import AsyncUnitOfWork

__all__ = [
    "ArtifactMetadataORM",
    "ArtifactMetadataRepository",
    "AsyncUnitOfWork",
    "Base",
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
    "utc_now",
]
