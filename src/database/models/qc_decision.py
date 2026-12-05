"""VisionInspect AI — QCDecisionORM Entity."""

from __future__ import annotations

import datetime
import uuid
from typing import TYPE_CHECKING, Any, Dict, List

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    String,
    Text,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.database.base import Base, JSONVariant
from src.quality.models import QCDecisionResult

if TYPE_CHECKING:
    from .inspection import InspectionORM


class QCDecisionORM(Base):
    """Persisted Phase 5C Quality Control decision audit record."""

    __tablename__ = "qc_decisions"
    __table_args__ = (
        CheckConstraint(
            "category IN ('bottle', 'metal_nut', 'tile')",
            name="valid_category",
        ),
        CheckConstraint(
            "disposition IN ('PASS', 'REVIEW', 'REWORK', 'REJECT', 'UNDECIDED')",
            name="valid_disposition",
        ),
        CheckConstraint(
            "operational_status IN ('DECISION_PRODUCED', 'POLICY_UNCONFIGURED', 'MODEL_UNAVAILABLE', 'DEGRADED_UNDECIDED', 'ERROR')",
            name="valid_operational_status",
        ),
        Index("ix_qc_decisions_inspection_decided", "inspection_id", "decided_at"),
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
    category: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    disposition: Mapped[str] = mapped_column(String(24), nullable=False, index=True)
    operational_status: Mapped[str] = mapped_column(String(32), nullable=False)
    model_agreement: Mapped[str] = mapped_column(String(32), nullable=False)
    policy_version: Mapped[str] = mapped_column(String(64), nullable=False)
    policy_configured: Mapped[bool] = mapped_column(Boolean, nullable=False)
    approval_status: Mapped[str] = mapped_column(String(64), nullable=False)

    reason_codes: Mapped[List[str]] = mapped_column(JSONVariant, nullable=False)
    evaluated_rule_ids: Mapped[List[str]] = mapped_column(JSONVariant, nullable=False)
    triggered_rule_ids: Mapped[List[str]] = mapped_column(JSONVariant, nullable=False)
    skipped_rule_ids: Mapped[List[str]] = mapped_column(JSONVariant, nullable=False)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    warnings: Mapped[List[str]] = mapped_column(JSONVariant, nullable=False)
    evidence_summary: Mapped[Dict[str, Any]] = mapped_column(JSONVariant, nullable=False)
    model_identities: Mapped[Dict[str, Any]] = mapped_column(JSONVariant, nullable=False)

    decided_at: Mapped[datetime.datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, index=True
    )

    inspection: Mapped[InspectionORM] = relationship(
        back_populates="qc_decisions",
        lazy="raise",
    )

    @classmethod
    def from_qc_result(
        cls,
        *,
        inspection_id: uuid.UUID,
        result: QCDecisionResult,
    ) -> QCDecisionORM:
        """Creates an ORM record from an immutable Phase 5C QCDecisionResult without mutating it."""
        decided_dt = datetime.datetime.fromisoformat(result.decided_at_utc)
        if decided_dt.tzinfo is None:
            decided_dt = decided_dt.replace(tzinfo=datetime.timezone.utc)

        return cls(
            inspection_id=inspection_id,
            category=result.category,
            disposition=result.disposition.value,
            operational_status=result.operational_status.value,
            model_agreement=result.model_agreement.value,
            policy_version=result.policy_version,
            policy_configured=result.policy_configured,
            approval_status=result.approval_status,
            reason_codes=[rc.value for rc in result.reason_codes],
            evaluated_rule_ids=list(result.evaluated_rule_ids),
            triggered_rule_ids=list(result.triggered_rule_ids),
            skipped_rule_ids=list(result.skipped_rule_ids),
            explanation=result.explanation,
            warnings=list(result.warnings),
            evidence_summary=dict(result.evidence_summary),
            model_identities=dict(result.model_identities),
            decided_at=decided_dt,
        )
