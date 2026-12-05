"""VisionInspect AI — ArtifactMetadataORM Entity referencing out-of-DB files."""

from __future__ import annotations

import datetime
import uuid
from typing import TYPE_CHECKING

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.base import Base, utc_now

if TYPE_CHECKING:
    from .inspection import InspectionORM


class ArtifactMetadataORM(Base):
    """Metadata pointer for visual or uploaded inspection binaries in external ArtifactStore."""

    __tablename__ = "artifact_metadata"
    __table_args__ = (
        CheckConstraint(
            "artifact_type IN ('original_image', 'patchcore_heatmap', 'unet_probability_map', "
            "'unet_binary_mask', 'unet_bbox_overlay', 'composite_visualization')",
            name="valid_artifact_type",
        ),
        CheckConstraint("size_bytes >= 0", name="non_negative_size_bytes"),
        UniqueConstraint("inspection_id", "artifact_type", name="uq_artifact_inspection_type"),
    )

    id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    inspection_id: Mapped[uuid.UUID] = mapped_column(
        Uuid(as_uuid=True),
        ForeignKey("inspections.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    artifact_type: Mapped[str] = mapped_column(String(48), nullable=False, index=True)
    storage_key: Mapped[str] = mapped_column(String(512), nullable=False, unique=True)
    content_type: Mapped[str] = mapped_column(String(64), nullable=False)
    size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )

    inspection: Mapped[InspectionORM] = relationship(
        back_populates="artifacts",
        lazy="raise",
    )
