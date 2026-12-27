"""SQLAlchemy ORM models for VisionInspect AI."""

from datetime import datetime, timezone
import uuid

from sqlalchemy import DateTime, Float, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.database.database import Base


def _generate_inspection_id() -> str:
    return f"insp_{uuid.uuid4().hex[:12]}"


class InspectionRecord(Base):
    """Stores metadata, measurements, decisions, and artifact paths per inspection."""

    __tablename__ = "inspections"

    id: Mapped[str] = mapped_column(
        String(32), primary_key=True, default=_generate_inspection_id
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        index=True,
    )
    category: Mapped[str] = mapped_column(String(64), index=True)
    model_name: Mapped[str] = mapped_column(String(64), index=True)
    model_version: Mapped[str] = mapped_column(String(64))

    anomaly_score: Mapped[float] = mapped_column(Float)
    defect_area_px: Mapped[int] = mapped_column(Integer)
    defect_area_pct: Mapped[float] = mapped_column(Float)
    region_count: Mapped[int] = mapped_column(Integer, default=0)
    bounding_boxes_json: Mapped[str] = mapped_column(Text, default="[]")

    decision: Mapped[str] = mapped_column(String(32), index=True)
    decision_reason: Mapped[str] = mapped_column(Text, default="")
    inference_time_ms: Mapped[float] = mapped_column(Float)

    image_width: Mapped[int] = mapped_column(Integer, default=256)
    image_height: Mapped[int] = mapped_column(Integer, default=256)
    original_filename: Mapped[str] = mapped_column(String(255), default="")

    original_image_path: Mapped[str] = mapped_column(String(512))
    mask_path: Mapped[str] = mapped_column(String(512))
    heatmap_path: Mapped[str] = mapped_column(String(512))
    overlay_path: Mapped[str] = mapped_column(String(512))
