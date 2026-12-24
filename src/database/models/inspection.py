"""VisionInspect AI — InspectionORM Entity."""

from __future__ import annotations

import datetime
import uuid
from typing import TYPE_CHECKING, List, Optional

from sqlalchemy import CheckConstraint, DateTime, Float, Index, Integer, String, Text, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.base import Base, utc_now

if TYPE_CHECKING:
    from .artifact_metadata import ArtifactMetadataORM
    from .model_execution import ModelExecutionORM
    from .qc_decision import QCDecisionORM


class InspectionORM(Base):
    """Master inspection record tracking submitted image metadata and overall lifecycle."""

    __tablename__ = "inspections"
    __table_args__ = (
        CheckConstraint(
            "category IN ('bottle', 'metal_nut', 'tile')",
            name="valid_category",
        ),
        CheckConstraint(
            "execution_mode IN ('patchcore', 'unet', 'dual')",
            name="valid_execution_mode",
        ),
        CheckConstraint(
            "lifecycle_status IN ('PENDING', 'PROCESSING', 'COMPLETED', 'PARTIAL_FAILURE', 'FAILED')",
            name="valid_lifecycle_status",
        ),
        Index(
            "ix_inspections_category_status_created",
            "category",
            "lifecycle_status",
            "created_at",
        ),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )
    category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    execution_mode: Mapped[str] = mapped_column(String(16), nullable=False)
    lifecycle_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="PENDING", index=True
    )
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )
    completed_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # Display & verification metadata only; raw binary bytes live in ArtifactStore.
    original_filename: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    original_content_type: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    original_size_bytes: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    original_image_sha256: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )

    image_width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    image_height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    processed_width: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    processed_height: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_duration_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    error_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # Explicit loading (`selectinload` in repository); `lazy='raise'` avoids hidden N+1 queries.
    model_executions: Mapped[List[ModelExecutionORM]] = relationship(
        back_populates="inspection",
        cascade="all, delete-orphan",
        lazy="raise",
    )
    qc_decisions: Mapped[List[QCDecisionORM]] = relationship(
        back_populates="inspection",
        cascade="all, delete-orphan",
        lazy="raise",
    )
    artifacts: Mapped[List[ArtifactMetadataORM]] = relationship(
        back_populates="inspection",
        cascade="all, delete-orphan",
        lazy="raise",
    )
