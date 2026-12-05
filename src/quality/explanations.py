"""VisionInspect AI — Reason Code & Human-Readable Explanation Builder."""

from __future__ import annotations

from typing import Dict, List, Tuple

from src.quality.enums import (
    ModelAgreementState,
    QCDisposition,
    QCOperationalStatus,
    ReasonCode,
)
from src.quality.models import InspectionEvidence, QCPolicyConfig


def build_reason_codes_and_explanation(
    *,
    evidence: InspectionEvidence,
    policy: QCPolicyConfig,
    disposition: QCDisposition,
    operational_status: QCOperationalStatus,
    agreement: ModelAgreementState,
    missing_required_models: Tuple[str, ...],
    missing_policy_param_rules: Tuple[str, ...],
) -> Tuple[Tuple[ReasonCode, ...], str, Tuple[str, ...]]:
    """Derives exact audited ReasonCodes, explanation text, and operational warnings."""
    codes: List[ReasonCode] = []
    warnings: List[str] = []

    def _add(code: ReasonCode) -> None:
        if code not in codes:
            codes.append(code)

    # 1. Observed model evidence codes (only when model actually ran)
    if evidence.patchcore is not None and evidence.patchcore.available:
        if evidence.patchcore.is_anomaly:
            _add(ReasonCode.PATCHCORE_ANOMALY_DETECTED)
        else:
            _add(ReasonCode.PATCHCORE_NO_ANOMALY)

    if evidence.unet is not None and evidence.unet.available:
        if evidence.unet.has_defect_pixels:
            _add(ReasonCode.UNET_DEFECT_PIXELS_PRESENT)
        else:
            _add(ReasonCode.UNET_NO_DEFECT_PIXELS)

    # 2. Agreement / unavailability codes
    if agreement == ModelAgreementState.BOTH_DETECTED:
        _add(ReasonCode.MODEL_AGREEMENT_ANOMALY)
    elif agreement == ModelAgreementState.NEITHER_DETECTED:
        _add(ReasonCode.MODEL_AGREEMENT_NORMAL)
    elif agreement in (
        ModelAgreementState.PATCHCORE_ONLY_ANOMALY,
        ModelAgreementState.UNET_ONLY_DEFECT,
    ):
        _add(ReasonCode.MODEL_DISAGREEMENT)
        warnings.append(
            f"PatchCore and U-Net produced divergent signals ({agreement.value})."
        )
    elif agreement == ModelAgreementState.NO_MODELS_AVAILABLE:
        _add(ReasonCode.ALL_MODELS_UNAVAILABLE)
    elif agreement == ModelAgreementState.PARTIAL_MODEL_UNAVAILABLE:
        if any(
            m is not None and m.failed
            for m in (evidence.patchcore, evidence.unet)
        ):
            _add(ReasonCode.PARTIAL_INFERENCE_FAILURE)
            warnings.append("Partial inference failure detected; missing outputs are not treated as normal.")

    if missing_required_models:
        _add(ReasonCode.REQUIRED_MODEL_UNAVAILABLE)

    # 3. Policy status & triggered disposition codes
    if not policy.policy_configured:
        _add(ReasonCode.QC_POLICY_UNCONFIGURED)
        warnings.append(
            f"Category '{policy.category}' QC policy ({policy.approval_status}) has no organization acceptance thresholds configured."
        )

    if missing_policy_param_rules:
        _add(ReasonCode.POLICY_PARAMETER_MISSING)
        warnings.append(
            f"Enabled rule(s) missing required parameters: {', '.join(missing_policy_param_rules)}."
        )

    if disposition == QCDisposition.REJECT:
        _add(ReasonCode.CRITICAL_REJECTION_RULE_TRIGGERED)
    elif disposition == QCDisposition.REWORK:
        _add(ReasonCode.REWORK_RULE_TRIGGERED)
    elif disposition == QCDisposition.REVIEW:
        _add(ReasonCode.REVIEW_RULE_TRIGGERED)
    elif disposition == QCDisposition.PASS:
        _add(ReasonCode.QC_ACCEPTANCE_CONDITIONS_MET)
    elif disposition == QCDisposition.UNDECIDED and operational_status == QCOperationalStatus.DECISION_PRODUCED:
        _add(ReasonCode.INSUFFICIENT_EVIDENCE)

    if policy.approval_status != "ORGANIZATION_APPROVED":
        warnings.append(
            f"Approval posture is '{policy.approval_status}'; disposition is configurable application logic, not a certified factory standard."
        )

    parts: List[str] = [
        f"Category '{evidence.category}' evaluated under policy v{policy.policy_version} -> disposition={disposition.value} (status={operational_status.value})."
    ]
    if agreement == ModelAgreementState.NO_MODELS_AVAILABLE:
        parts.append("No usable ML model evidence was available.")
    elif missing_required_models:
        parts.append(
            f"Required model(s) unavailable/failed: {', '.join(missing_required_models)}; routing fail-safe to UNDECIDED."
        )
    elif not policy.policy_configured:
        parts.append(
            f"Model agreement={agreement.value}, but organizational QC acceptance thresholds are unconfigured; fail-safe UNDECIDED returned."
        )
    elif missing_policy_param_rules:
        parts.append(
            f"Enabled policy rule(s) lacked required parameters ({', '.join(missing_policy_param_rules)}); fail-safe UNDECIDED returned."
        )
    else:
        parts.append(f"Model agreement={agreement.value}.")

    if evidence.patchcore is not None and evidence.patchcore.available:
        parts.append(
            f"PatchCore distance={evidence.patchcore.anomaly_score:.4f} vs calibrated threshold={evidence.patchcore.calibrated_threshold:.4f} (is_anomaly={evidence.patchcore.is_anomaly})."
        )
    if evidence.unet is not None and evidence.unet.available:
        parts.append(
            f"U-Net defect_pixels={evidence.unet.total_defect_pixels} ({evidence.unet.defect_area_ratio_pct:.4f}%), components={evidence.unet.component_count}."
        )

    return tuple(codes), " ".join(parts), tuple(warnings)


def build_evidence_summary(evidence: InspectionEvidence) -> Dict[str, object]:
    """Builds a compact, JSON-safe summary dictionary preserving score-space boundaries."""
    summary: Dict[str, object] = {
        "category": evidence.category,
        "execution_mode": evidence.execution_mode,
        "execution_status": evidence.execution_status,
        "input_dimensions": [evidence.input_width, evidence.input_height],
        "processed_dimensions": [evidence.processed_width, evidence.processed_height],
        "errors": dict(evidence.errors),
    }
    if evidence.patchcore is not None:
        pc = evidence.patchcore
        summary["patchcore"] = {
            "available": pc.available,
            "failed": pc.failed,
            "score_space": pc.score_space,
            "anomaly_score": pc.anomaly_score,
            "calibrated_threshold": pc.calibrated_threshold,
            "is_anomaly": pc.is_anomaly,
            "protocol": pc.protocol,
        }
    if evidence.unet is not None:
        un = evidence.unet
        summary["unet"] = {
            "available": un.available,
            "failed": un.failed,
            "score_space": un.score_space,
            "calibrated_pixel_threshold": un.calibrated_pixel_threshold,
            "has_defect_pixels": un.has_defect_pixels,
            "component_count": un.component_count,
            "total_defect_pixels": un.total_defect_pixels,
            "defect_area_ratio_pct": un.defect_area_ratio_pct,
            "largest_component_pixels": un.largest_component_pixels,
            "largest_component_area_ratio_pct": un.largest_component_area_ratio_pct,
        }
    return summary


def build_model_identities(evidence: InspectionEvidence) -> Dict[str, object]:
    """Extracts SHA-256 and calibration provenance without leaking paths or secrets."""
    identities: Dict[str, object] = {}
    if evidence.patchcore is not None:
        identities["patchcore"] = {
            "available": evidence.patchcore.available,
            "protocol": evidence.patchcore.protocol,
            "calibration_protocol": evidence.patchcore.calibration_protocol,
            "artifact_sha256": evidence.patchcore.artifact_sha256,
        }
    if evidence.unet is not None:
        identities["unet"] = {
            "available": evidence.unet.available,
            "checkpoint_sha256": evidence.unet.checkpoint_sha256,
            "threshold_source": evidence.unet.threshold_source,
            "calibrated_pixel_threshold": evidence.unet.calibrated_pixel_threshold,
        }
    return identities
