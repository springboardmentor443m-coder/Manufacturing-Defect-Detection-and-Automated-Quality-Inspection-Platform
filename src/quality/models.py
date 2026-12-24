"""VisionInspect AI — Quality Control Evidence, Policy, and Decision Contracts (Pydantic v2).

All models are frozen (`ConfigDict(frozen=True, extra='forbid')`), strictly validated
against NaN/Inf/category mismatches, and decoupled from inference execution, FastAPI,
and PostgreSQL.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, Literal, Optional, Tuple, Union

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from src.inference.registry import APPROVED_CATEGORIES

if TYPE_CHECKING:
    from src.inference.base import RunnerPrediction
    from src.inference.dispatcher import DispatchResult
    from src.postprocessing.postprocessor import MaskPostProcessResult
from src.quality.enums import (
    ModelAgreementState,
    QCDisposition,
    QCOperationalStatus,
    ReasonCode,
    RuleOutcomeState,
)
from src.quality.exceptions import (
    InvalidQCEvidenceError,
    InvalidQCPolicyError,
    QCCategoryMismatchError,
    QCPolicyNotFoundError,
    QCProtocolError,
)

ALLOWED_EVIDENCE_PROTOCOLS: Tuple[str, ...] = ("protocol_b", "protocol_a")
ALLOWED_DISPATCH_MODES: Tuple[str, ...] = ("patchcore", "unet", "dual")


def _validate_category_slug(category: str) -> str:
    if not isinstance(category, str) or not category.strip():
        raise InvalidQCEvidenceError(
            f"Category must be a non-empty string in {APPROVED_CATEGORIES}."
        )
    norm = category.strip().lower()
    if norm not in APPROVED_CATEGORIES:
        raise InvalidQCEvidenceError(
            f"Unsupported category '{category}'. Expected one of {APPROVED_CATEGORIES}."
        )
    return norm


def _ensure_finite(value: Optional[float], label: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise InvalidQCEvidenceError(f"{label} must be numeric, got {value!r}.")
    fval = float(value)
    if not math.isfinite(fval):
        raise InvalidQCEvidenceError(f"{label} must be finite, got {value!r}.")
    return fval


# ---------------------------------------------------------------------------
# Evidence Contracts
# ---------------------------------------------------------------------------

class PatchCoreEvidence(BaseModel):
    """Validated PatchCore distance-space anomaly evidence (NOT probability)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str
    available: bool
    failed: bool = False
    error_message: Optional[str] = None
    anomaly_score: Optional[float] = None
    calibrated_threshold: Optional[float] = None
    is_anomaly: Optional[bool] = None
    protocol: Optional[str] = None
    calibration_protocol: Optional[str] = None
    artifact_sha256: Optional[str] = None
    score_space: str = "unbounded_euclidean_knn_distance"
    inference_duration_ms: Optional[float] = None

    @field_validator("category")
    @classmethod
    def _val_cat(cls, value: str) -> str:
        return _validate_category_slug(value)

    @field_validator("score_space")
    @classmethod
    def _val_score_space(cls, value: str) -> str:
        if "prob" in value.lower() or "percent" in value.lower():
            raise InvalidQCEvidenceError(
                f"PatchCore score_space must remain Euclidean distance, not probability: {value!r}."
            )
        return value

    @field_validator("protocol")
    @classmethod
    def _val_protocol(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        norm = value.strip().lower()
        if norm not in ALLOWED_EVIDENCE_PROTOCOLS:
            raise QCProtocolError(
                f"Unknown PatchCore protocol {value!r}; expected {ALLOWED_EVIDENCE_PROTOCOLS}."
            )
        return norm

    @field_validator("anomaly_score", "calibrated_threshold", "inference_duration_ms")
    @classmethod
    def _val_floats(cls, value: Optional[float], info: Any) -> Optional[float]:
        return _ensure_finite(value, f"PatchCoreEvidence.{info.field_name}")

    @model_validator(mode="after")
    def _check_consistency(self) -> PatchCoreEvidence:
        if self.available:
            if self.failed:
                raise InvalidQCEvidenceError("PatchCoreEvidence cannot be both available=True and failed=True.")
            if (
                self.anomaly_score is None
                or self.calibrated_threshold is None
                or self.is_anomaly is None
            ):
                raise InvalidQCEvidenceError(
                    "Available PatchCoreEvidence must include anomaly_score, calibrated_threshold, and is_anomaly."
                )
        return self


class DefectComponentEvidence(BaseModel):
    """Pixel-space geometry summary for one U-Net connected defect component."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    component_id: int = Field(ge=0)
    bbox: Tuple[int, int, int, int]
    centroid: Tuple[float, float]
    pixel_area: int = Field(ge=1)
    area_ratio_pct: float = Field(ge=0.0, le=100.0)
    coordinate_space: Literal["original", "processed"] = "processed"
    coordinate_convention: str = "half_open_[xmin,ymin,xmax,ymax)"

    @model_validator(mode="after")
    def _val_geom(self) -> DefectComponentEvidence:
        xmin, ymin, xmax, ymax = self.bbox
        if xmin < 0 or ymin < 0 or xmax <= xmin or ymax <= ymin:
            raise InvalidQCEvidenceError(
                f"Invalid bounding box {self.bbox} for component {self.component_id}."
            )
        cx, cy = self.centroid
        if not (math.isfinite(cx) and math.isfinite(cy)) or cx < 0.0 or cy < 0.0:
            raise InvalidQCEvidenceError(
                f"Invalid centroid {self.centroid} for component {self.component_id}."
            )
        if not math.isfinite(self.area_ratio_pct):
            raise InvalidQCEvidenceError("Component area_ratio_pct must be finite.")
        return self


class UNetEvidence(BaseModel):
    """Validated U-Net segmentation & connected-component evidence."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str
    available: bool
    failed: bool = False
    error_message: Optional[str] = None
    calibrated_pixel_threshold: Optional[float] = None
    threshold_source: Optional[str] = None
    has_defect_pixels: Optional[bool] = None
    component_count: Optional[int] = Field(default=None, ge=0)
    total_defect_pixels: Optional[int] = Field(default=None, ge=0)
    defect_area_ratio_pct: Optional[float] = None
    largest_component_pixels: Optional[int] = Field(default=None, ge=0)
    largest_component_area_ratio_pct: Optional[float] = None
    max_probability: Optional[float] = None
    mean_probability: Optional[float] = None
    components: Tuple[DefectComponentEvidence, ...] = ()
    checkpoint_sha256: Optional[str] = None
    score_space: str = "sigmoid_pixel_probability"
    inference_duration_ms: Optional[float] = None

    @field_validator("category")
    @classmethod
    def _val_cat(cls, value: str) -> str:
        return _validate_category_slug(value)

    @field_validator(
        "calibrated_pixel_threshold",
        "max_probability",
        "mean_probability",
    )
    @classmethod
    def _val_probs(cls, value: Optional[float], info: Any) -> Optional[float]:
        val = _ensure_finite(value, f"UNetEvidence.{info.field_name}")
        if val is not None and not (0.0 <= val <= 1.0):
            raise InvalidQCEvidenceError(
                f"UNetEvidence.{info.field_name} must lie in [0.0, 1.0], got {val}."
            )
        return val

    @field_validator("defect_area_ratio_pct", "largest_component_area_ratio_pct")
    @classmethod
    def _val_pcts(cls, value: Optional[float], info: Any) -> Optional[float]:
        val = _ensure_finite(value, f"UNetEvidence.{info.field_name}")
        if val is not None and not (0.0 <= val <= 100.0):
            raise InvalidQCEvidenceError(
                f"UNetEvidence.{info.field_name} must lie in [0.0, 100.0], got {val}."
            )
        return val

    @field_validator("inference_duration_ms")
    @classmethod
    def _val_dur(cls, value: Optional[float]) -> Optional[float]:
        return _ensure_finite(value, "UNetEvidence.inference_duration_ms")

    @model_validator(mode="after")
    def _check_consistency(self) -> UNetEvidence:
        if not self.available:
            return self
        if self.failed:
            raise InvalidQCEvidenceError("UNetEvidence cannot be both available=True and failed=True.")
        required_attrs = (
            self.calibrated_pixel_threshold,
            self.has_defect_pixels,
            self.component_count,
            self.total_defect_pixels,
            self.defect_area_ratio_pct,
        )
        if any(attr is None for attr in required_attrs):
            raise InvalidQCEvidenceError(
                "Available UNetEvidence must include calibrated_pixel_threshold, has_defect_pixels, "
                "component_count, total_defect_pixels, and defect_area_ratio_pct."
            )
        if self.components and self.component_count != len(self.components):
            raise InvalidQCEvidenceError(
                f"component_count ({self.component_count}) mismatches components length ({len(self.components)})."
            )
        if (
            self.largest_component_pixels is not None
            and self.total_defect_pixels is not None
            and self.largest_component_pixels > self.total_defect_pixels
        ):
            raise InvalidQCEvidenceError(
                f"largest_component_pixels ({self.largest_component_pixels}) cannot exceed "
                f"total_defect_pixels ({self.total_defect_pixels})."
            )
        if self.has_defect_pixels is False and self.total_defect_pixels != 0:
            raise InvalidQCEvidenceError(
                "has_defect_pixels=False requires total_defect_pixels == 0."
            )
        if self.has_defect_pixels is True and self.total_defect_pixels == 0 and self.component_count == 0:
            raise InvalidQCEvidenceError(
                "has_defect_pixels=True requires non-zero foreground defect pixels/components."
            )
        return self


class InspectionEvidence(BaseModel):
    """Unified immutable evidence contract consumed by QCDecisionEngine."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str
    input_width: int = Field(gt=0)
    input_height: int = Field(gt=0)
    processed_width: int = Field(gt=0)
    processed_height: int = Field(gt=0)
    preprocessing_color_space: str = "RGB"
    execution_mode: Literal["patchcore", "unet", "dual"] = "dual"
    execution_status: str = "COMPLETED"
    total_duration_ms: Optional[float] = None
    errors: Dict[str, str] = Field(default_factory=dict)
    patchcore: Optional[PatchCoreEvidence] = None
    unet: Optional[UNetEvidence] = None

    @field_validator("category")
    @classmethod
    def _val_cat(cls, value: str) -> str:
        return _validate_category_slug(value)

    @field_validator("total_duration_ms")
    @classmethod
    def _val_dur(cls, value: Optional[float]) -> Optional[float]:
        return _ensure_finite(value, "InspectionEvidence.total_duration_ms")

    @model_validator(mode="after")
    def _validate_category_isolation(self) -> InspectionEvidence:
        if self.patchcore is not None and self.patchcore.category != self.category:
            raise QCCategoryMismatchError(
                f"PatchCore evidence category '{self.patchcore.category}' mismatches inspection category '{self.category}'."
            )
        if self.unet is not None and self.unet.category != self.category:
            raise QCCategoryMismatchError(
                f"U-Net evidence category '{self.unet.category}' mismatches inspection category '{self.category}'."
            )
        return self


# ---------------------------------------------------------------------------
# Phase 5B -> Phase 5C Adapter
# ---------------------------------------------------------------------------

def _sanitize_error_text(msg: Optional[str]) -> Optional[str]:
    if not msg:
        return msg
    lowered = msg.lower()
    if "postgresql" in lowered or "password" in lowered:
        return "Model execution failed due to internal error."
    return str(msg)


def _patchcore_evidence_from_prediction(
    pred: Optional[RunnerPrediction],
    *,
    category: str,
    err_msg: Optional[str],
) -> PatchCoreEvidence:
    if pred is None or not pred.success or pred.patchcore_output is None:
        return PatchCoreEvidence(
            category=category,
            available=False,
            failed=bool(err_msg or (pred is not None and not pred.success)),
            error_message=_sanitize_error_text(err_msg) or ("Missing PatchCore prediction." if pred is None else "PatchCore prediction failed."),
        )

    if pred.category != category or pred.patchcore_output.category != category:
        raise QCCategoryMismatchError(
            f"PatchCore prediction category '{pred.category}' mismatches '{category}'."
        )
    pc = pred.patchcore_output
    if not bool(np.isfinite(pc.anomaly_map).all()):
        raise InvalidQCEvidenceError("PatchCore anomaly_map contains NaN or Inf values.")

    return PatchCoreEvidence(
        category=pc.category,
        available=True,
        failed=False,
        error_message=None,
        anomaly_score=float(pc.anomaly_score),
        calibrated_threshold=float(pc.calibrated_threshold),
        is_anomaly=bool(pc.is_anomaly),
        protocol=pc.protocol,
        calibration_protocol=pc.calibration_protocol,
        artifact_sha256=pc.artifact_sha256,
        score_space=pc.score_space,
        inference_duration_ms=float(pred.inference_duration_ms),
    )


def _unet_evidence_from_prediction(
    pred: Optional[RunnerPrediction],
    postprocess_result: Optional[MaskPostProcessResult],
    *,
    category: str,
    err_msg: Optional[str],
) -> UNetEvidence:
    if pred is None or not pred.success or pred.unet_output is None:
        return UNetEvidence(
            category=category,
            available=False,
            failed=bool(err_msg or (pred is not None and not pred.success)),
            error_message=_sanitize_error_text(err_msg) or ("Missing U-Net prediction." if pred is None else "U-Net prediction failed."),
        )

    if pred.category != category or pred.unet_output.category != category:
        raise QCCategoryMismatchError(
            f"U-Net prediction category '{pred.category}' mismatches '{category}'."
        )
    un = pred.unet_output
    if not bool(np.isfinite(un.probability_map).all()):
        raise InvalidQCEvidenceError("U-Net probability_map contains NaN or Inf values.")
    if not bool(np.isin(un.binary_mask, (0, 1)).all()):
        raise InvalidQCEvidenceError("U-Net binary_mask contains non-binary values.")

    if postprocess_result is not None:
        if (postprocess_result.processed_width, postprocess_result.processed_height) != (
            pred.processed_width,
            pred.processed_height,
        ):
            raise InvalidQCEvidenceError(
                "Post-processing processed grid dimensions mismatch U-Net prediction."
            )
        comp_evidences = tuple(
            DefectComponentEvidence(
                component_id=c.component_id,
                bbox=c.bbox,
                centroid=c.centroid,
                pixel_area=c.pixel_area,
                area_ratio_pct=c.area_ratio_pct,
                coordinate_space=c.coordinate_space,  # type: ignore[arg-type]
                coordinate_convention=c.coordinate_convention,
            )
            for c in postprocess_result.components
        )
        comp_count = int(postprocess_result.defect_count)
        total_px = int(postprocess_result.total_defect_pixels)
        area_pct = float(postprocess_result.total_defect_area_pct)
        largest_px = max((c.pixel_area for c in comp_evidences), default=0)
        largest_pct = max((c.area_ratio_pct for c in comp_evidences), default=0.0)
        has_pixels = bool(total_px > 0)
    else:
        comp_evidences = ()
        comp_count = 0
        total_px = int(un.predicted_defect_pixels)
        area_pct = float(un.predicted_defect_area_pct)
        largest_px = None
        largest_pct = None
        has_pixels = bool(total_px > 0)

    return UNetEvidence(
        category=un.category,
        available=True,
        failed=False,
        error_message=None,
        calibrated_pixel_threshold=float(un.calibrated_threshold),
        threshold_source=un.threshold_source,
        has_defect_pixels=has_pixels,
        component_count=comp_count,
        total_defect_pixels=total_px,
        defect_area_ratio_pct=area_pct,
        largest_component_pixels=largest_px,
        largest_component_area_ratio_pct=largest_pct,
        max_probability=float(un.max_probability),
        mean_probability=float(un.mean_probability),
        components=comp_evidences,
        checkpoint_sha256=un.checkpoint_sha256,
        score_space=un.score_space,
        inference_duration_ms=float(pred.inference_duration_ms),
    )


def evidence_from_phase5b(
    dispatch_result: DispatchResult,
    postprocess_result: Optional[MaskPostProcessResult] = None,
) -> InspectionEvidence:
    """Translates Phase 5B inference & OpenCV outputs into validated QC evidence."""
    from src.inference.dispatcher import DispatchResult as _DispatchResult

    if not isinstance(dispatch_result, _DispatchResult):
        raise InvalidQCEvidenceError(
            f"Expected DispatchResult, got {type(dispatch_result).__name__}."
        )
    norm_cat = _validate_category_slug(dispatch_result.category)
    if dispatch_result.protocol.strip().lower() not in ALLOWED_EVIDENCE_PROTOCOLS:
        raise QCProtocolError(
            f"Unsupported protocol in DispatchResult: {dispatch_result.protocol!r}."
        )

    errors_clean = {
        k: _sanitize_error_text(v) or ""
        for k, v in dispatch_result.errors.items()
    }

    pc_ev = None
    if dispatch_result.mode in ("patchcore", "dual"):
        pc_ev = _patchcore_evidence_from_prediction(
            dispatch_result.patchcore_prediction,
            category=norm_cat,
            err_msg=errors_clean.get("patchcore"),
        )

    unet_ev = None
    if dispatch_result.mode in ("unet", "dual"):
        unet_ev = _unet_evidence_from_prediction(
            dispatch_result.unet_prediction,
            postprocess_result,
            category=norm_cat,
            err_msg=errors_clean.get("unet"),
        )

    return InspectionEvidence(
        category=norm_cat,
        input_width=dispatch_result.input_width,
        input_height=dispatch_result.input_height,
        processed_width=dispatch_result.processed_width,
        processed_height=dispatch_result.processed_height,
        execution_mode=dispatch_result.mode,  # type: ignore[arg-type]
        execution_status=dispatch_result.status,
        total_duration_ms=dispatch_result.total_duration_ms,
        errors=errors_clean,
        patchcore=pc_ev,
        unet=unet_ev,
    )


# ---------------------------------------------------------------------------
# QC Policy Configuration Schema
# ---------------------------------------------------------------------------

class ConditionRuleConfig(BaseModel):
    """Explicit predicate specification for a configurable QC decision rule."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    enabled: bool = False
    require_patchcore_anomaly: Optional[bool] = None
    require_unet_defect_pixels: Optional[bool] = None
    min_component_count: Optional[int] = Field(default=None, ge=0)
    max_component_count: Optional[int] = Field(default=None, ge=0)
    min_area_ratio_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    max_area_ratio_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    min_largest_component_area_ratio_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    max_largest_component_area_ratio_pct: Optional[float] = Field(default=None, ge=0.0, le=100.0)
    trigger_on_agreement_states: Tuple[ModelAgreementState, ...] = ()

    @field_validator("rule_id")
    @classmethod
    def _val_rule_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise InvalidQCPolicyError("rule_id must be a non-empty string.")
        return cleaned

    def has_any_predicate(self) -> bool:
        return any(
            (
                self.require_patchcore_anomaly is not None,
                self.require_unet_defect_pixels is not None,
                self.min_component_count is not None,
                self.max_component_count is not None,
                self.min_area_ratio_pct is not None,
                self.max_area_ratio_pct is not None,
                self.min_largest_component_area_ratio_pct is not None,
                self.max_largest_component_area_ratio_pct is not None,
                len(self.trigger_on_agreement_states) > 0,
            )
        )

    @model_validator(mode="after")
    def _val_bounds(self) -> ConditionRuleConfig:
        for attr in (
            "min_area_ratio_pct",
            "max_area_ratio_pct",
            "min_largest_component_area_ratio_pct",
            "max_largest_component_area_ratio_pct",
        ):
            val = getattr(self, attr)
            if val is not None and not math.isfinite(val):
                raise InvalidQCPolicyError(f"Policy parameter {attr} must be finite.")
        if (
            self.min_component_count is not None
            and self.max_component_count is not None
            and self.min_component_count > self.max_component_count
        ):
            raise InvalidQCPolicyError("min_component_count cannot exceed max_component_count.")
        if (
            self.min_area_ratio_pct is not None
            and self.max_area_ratio_pct is not None
            and self.min_area_ratio_pct > self.max_area_ratio_pct
        ):
            raise InvalidQCPolicyError("min_area_ratio_pct cannot exceed max_area_ratio_pct.")
        return self


class QCPolicyConfig(BaseModel):
    """Strict category-isolated manufacturing quality policy configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str
    policy_version: str
    category: str
    policy_configured: bool
    approval_status: Literal[
        "UNAPPROVED_PENDING_ORG_SPEC",
        "SYNTHETIC_TEST_POLICY",
        "ORGANIZATION_APPROVED",
    ]
    required_models: Tuple[Literal["patchcore", "unet"], ...]
    on_disagreement_disposition: Optional[QCDisposition] = None
    reject_rule: ConditionRuleConfig
    rework_rule: ConditionRuleConfig
    review_rule: ConditionRuleConfig
    acceptance_rule: ConditionRuleConfig
    notes: Optional[str] = None

    @field_validator("schema_version", "policy_version")
    @classmethod
    def _val_non_empty(cls, value: str, info: Any) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise InvalidQCPolicyError(f"{info.field_name} must be non-empty.")
        return cleaned

    @field_validator("category")
    @classmethod
    def _val_cat(cls, value: str) -> str:
        norm = value.strip().lower()
        if norm not in APPROVED_CATEGORIES:
            raise InvalidQCPolicyError(
                f"Unsupported policy category {value!r}; expected {APPROVED_CATEGORIES}."
            )
        return norm

    @model_validator(mode="after")
    def _check_policy_structure(self) -> QCPolicyConfig:
        if not self.required_models:
            raise InvalidQCPolicyError("required_models must declare at least one model.")
        if self.policy_configured:
            if not self.acceptance_rule.enabled and not self.reject_rule.enabled and not self.review_rule.enabled:
                raise InvalidQCPolicyError(
                    "Configured QC policy must enable at least one rule."
                )
        return self


def load_qc_policy(
    category: str,
    *,
    policy_dir: Union[str, Path] = Path("configs/quality"),
) -> QCPolicyConfig:
    """Loads and strictly validates a category-specific QC policy YAML without fallback."""
    norm_cat = _validate_category_slug(category)
    base_dir = Path(policy_dir)
    policy_path = base_dir / f"{norm_cat}.yaml"
    if not policy_path.is_file():
        raise QCPolicyNotFoundError(
            f"Missing QC policy YAML for category '{norm_cat}'."
        )

    try:
        raw_obj = yaml.safe_load(policy_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
        raise InvalidQCPolicyError(
            f"Malformed QC policy YAML for '{norm_cat}': {exc}"
        ) from exc

    if not isinstance(raw_obj, dict):
        raise InvalidQCPolicyError(f"QC policy YAML for '{norm_cat}' must be a mapping.")

    raw_cat = raw_obj.get("category")
    if isinstance(raw_cat, str) and raw_cat.strip().lower() != norm_cat:
        raise QCCategoryMismatchError(
            f"QC policy category mismatch: requested '{norm_cat}', file declares '{raw_cat}'."
        )

    try:
        return QCPolicyConfig.model_validate(raw_obj)
    except ValidationError as exc:
        raise InvalidQCPolicyError(
            f"Invalid QC policy schema for '{norm_cat}': {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Rule & Decision Outputs
# ---------------------------------------------------------------------------

class RuleEvaluationRecord(BaseModel):
    """Single rule audit entry recording outcome and exact justification."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rule_id: str
    outcome: RuleOutcomeState
    target_disposition: Optional[QCDisposition] = None
    matched: bool = False
    reason: str
    details: Dict[str, Any] = Field(default_factory=dict)


class QCDecisionResult(BaseModel):
    """Deterministic, JSON-serializable, auditable Quality Control decision output."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    disposition: QCDisposition
    operational_status: QCOperationalStatus
    category: str
    policy_version: str
    policy_configured: bool
    approval_status: str
    evaluated_rule_ids: Tuple[str, ...]
    triggered_rule_ids: Tuple[str, ...]
    skipped_rule_ids: Tuple[str, ...]
    skipped_reasons: Dict[str, str]
    rule_evaluations: Tuple[RuleEvaluationRecord, ...]
    model_agreement: ModelAgreementState
    evidence_summary: Dict[str, Any]
    reason_codes: Tuple[ReasonCode, ...]
    explanation: str
    warnings: Tuple[str, ...]
    decided_at_utc: str
    model_identities: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Returns a deterministic, JSON-compatible dictionary representation."""
        return self.model_dump(mode="json")
