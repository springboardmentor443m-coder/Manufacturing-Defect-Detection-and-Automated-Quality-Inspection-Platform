"""VisionInspect AI — Inspection API Request and Response Schemas (Pydantic v2)."""

from __future__ import annotations

import datetime
import uuid
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict


class ModelExecutionSummarySchema(BaseModel):
    """Per-model execution output preserving strictly separated score spaces."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID
    model_type: Literal["patchcore", "unet"]
    execution_status: Literal["SUCCEEDED", "FAILED"]
    score_space: Optional[str] = None
    raw_anomaly_score: Optional[float] = None
    calibrated_threshold: Optional[float] = None
    is_anomaly: Optional[bool] = None
    has_defect_pixels: Optional[bool] = None
    component_count: Optional[int] = None
    predicted_defect_pixels: Optional[int] = None
    predicted_defect_area_pct: Optional[float] = None
    max_probability: Optional[float] = None
    mean_probability: Optional[float] = None
    components_summary: Optional[List[Dict[str, Any]]] = None
    artifact_sha256: Optional[str] = None
    model_protocol: Optional[str] = None
    calibration_protocol: Optional[str] = None
    duration_ms: Optional[float] = None
    error_code: Optional[str] = None
    error_message: Optional[str] = None


class QCDecisionSummarySchema(BaseModel):
    """Auditable Phase 5C Quality Control decision response."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID
    disposition: Literal["PASS", "REVIEW", "REWORK", "REJECT", "UNDECIDED"]
    operational_status: str
    model_agreement: str
    policy_version: str
    policy_configured: bool
    approval_status: str
    reason_codes: List[str]
    evaluated_rule_ids: List[str]
    triggered_rule_ids: List[str]
    skipped_rule_ids: List[str]
    explanation: str
    warnings: List[str]
    decided_at: datetime.datetime


class ArtifactLinkSchema(BaseModel):
    """Safe HTTP retrieval metadata for persisted visual artifacts (no local paths)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: uuid.UUID
    artifact_type: str
    content_type: str
    size_bytes: int
    sha256: str
    created_at: datetime.datetime
    download_url: str


class InspectionResponse(BaseModel):
    """Full inspection outcome returned by POST /inspections and GET /inspections/{id}."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    inspection_id: uuid.UUID
    category: str
    model_mode: Literal["patchcore", "unet", "dual"]
    lifecycle_status: str
    created_at: datetime.datetime
    completed_at: Optional[datetime.datetime] = None
    original_filename: Optional[str] = None
    original_content_type: Optional[str] = None
    original_size_bytes: Optional[int] = None
    original_image_sha256: Optional[str] = None
    image_width: Optional[int] = None
    image_height: Optional[int] = None
    processed_width: Optional[int] = None
    processed_height: Optional[int] = None
    total_duration_ms: Optional[float] = None
    error_summary: Optional[str] = None
    model_executions: List[ModelExecutionSummarySchema]
    qc_decision: Optional[QCDecisionSummarySchema] = None
    artifacts: List[ArtifactLinkSchema]
