"""VisionInspect AI — ModelExecutionORM Entity preserving separate PatchCore & U-Net semantics."""

from __future__ import annotations

import datetime
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.base import Base, JSONVariant, utc_now

if TYPE_CHECKING:
    from .inspection import InspectionORM


class ModelExecutionORM(Base):
    """Per-model execution record keeping PatchCore k-NN distances and U-Net probabilities distinct."""

    __tablename__ = "model_executions"
    __table_args__ = (
        CheckConstraint(
            "category IN ('bottle', 'metal_nut', 'tile')",
            name="valid_category",
        ),
        CheckConstraint(
            "model_type IN ('patchcore', 'unet')",
            name="valid_model_type",
        ),
        CheckConstraint(
            "execution_status IN ('SUCCEEDED', 'FAILED')",
            name="valid_execution_status",
        ),
        UniqueConstraint("inspection_id", "model_type", name="uq_model_exec_inspection_type"),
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
    category: Mapped[str] = mapped_column(String(32), nullable=False)
    model_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    artifact_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    model_protocol: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    calibration_protocol: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    execution_status: Mapped[str] = mapped_column(String(32), nullable=False)

    started_at: Mapped[Optional[datetime.datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    duration_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)

    # Distinct score semantics
    score_space: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    raw_anomaly_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    calibrated_threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    is_anomaly: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)

    # U-Net segmentation summary fields (strictly NULL for PatchCore executions)
    has_defect_pixels: Mapped[Optional[bool]] = mapped_column(Boolean, nullable=True)
    component_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    predicted_defect_pixels: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    predicted_defect_area_pct: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    max_probability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    mean_probability: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    components_summary: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(
        JSONVariant, nullable=True
    )

    error_code: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    inspection: Mapped[InspectionORM] = relationship(
        back_populates="model_executions",
        lazy="raise",
    )
