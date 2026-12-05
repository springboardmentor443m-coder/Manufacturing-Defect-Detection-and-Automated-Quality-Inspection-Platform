"""VisionInspect AI — Independently Testable Quality Control Rules."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from src.quality.enums import ModelAgreementState, QCDisposition, RuleOutcomeState
from src.quality.models import (
    ConditionRuleConfig,
    InspectionEvidence,
    RuleEvaluationRecord,
)


def evaluate_patchcore_rule(evidence: InspectionEvidence) -> RuleEvaluationRecord:
    """Rule A: Evaluates objective PatchCore anomaly evidence using its calibrated policy."""
    pc = evidence.patchcore
    if pc is None or not pc.available:
        reason = (
            f"PatchCore unavailable/failed: {pc.error_message}"
            if pc is not None and pc.error_message
            else "PatchCore evidence not present."
        )
        return RuleEvaluationRecord(
            rule_id="rule_patchcore_evidence",
            outcome=RuleOutcomeState.SKIPPED,
            matched=False,
            reason=reason,
            details={"available": False},
        )

    assert pc.is_anomaly is not None and pc.anomaly_score is not None and pc.calibrated_threshold is not None
    outcome = RuleOutcomeState.TRIGGERED if pc.is_anomaly else RuleOutcomeState.NOT_TRIGGERED
    reason = (
        f"PatchCore calibrated distance {pc.anomaly_score:.4f} exceeds threshold {pc.calibrated_threshold:.4f}."
        if pc.is_anomaly
        else f"PatchCore calibrated distance {pc.anomaly_score:.4f} does not exceed threshold {pc.calibrated_threshold:.4f}."
    )
    return RuleEvaluationRecord(
        rule_id="rule_patchcore_evidence",
        outcome=outcome,
        matched=bool(pc.is_anomaly),
        reason=reason,
        details={
            "available": True,
            "is_anomaly": bool(pc.is_anomaly),
            "anomaly_score": float(pc.anomaly_score),
            "calibrated_threshold": float(pc.calibrated_threshold),
            "score_space": pc.score_space,
            "protocol": pc.protocol,
        },
    )


def evaluate_unet_rule(evidence: InspectionEvidence) -> RuleEvaluationRecord:
    """Rule B: Evaluates calibrated U-Net segmentation mask & connected-component geometry."""
    un = evidence.unet
    if un is None or not un.available:
        reason = (
            f"U-Net unavailable/failed: {un.error_message}"
            if un is not None and un.error_message
            else "U-Net evidence not present."
        )
        return RuleEvaluationRecord(
            rule_id="rule_unet_evidence",
            outcome=RuleOutcomeState.SKIPPED,
            matched=False,
            reason=reason,
            details={"available": False},
        )

    has_defects = bool(un.has_defect_pixels)
    outcome = RuleOutcomeState.TRIGGERED if has_defects else RuleOutcomeState.NOT_TRIGGERED
    reason = (
        f"U-Net mask predicts {un.total_defect_pixels} foreground pixels ({un.defect_area_ratio_pct:.4f}%) across {un.component_count} connected component(s)."
        if has_defects
        else "U-Net calibrated binary segmentation mask contains 0 defect pixels."
    )
    return RuleEvaluationRecord(
        rule_id="rule_unet_evidence",
        outcome=outcome,
        matched=has_defects,
        reason=reason,
        details={
            "available": True,
            "has_defect_pixels": has_defects,
            "component_count": un.component_count,
            "total_defect_pixels": un.total_defect_pixels,
            "defect_area_ratio_pct": un.defect_area_ratio_pct,
            "largest_component_pixels": un.largest_component_pixels,
            "largest_component_area_ratio_pct": un.largest_component_area_ratio_pct,
            "calibrated_pixel_threshold": un.calibrated_pixel_threshold,
        },
    )


def classify_model_agreement(evidence: InspectionEvidence) -> ModelAgreementState:
    """Rule C: Classifies explicit agreement or disagreement across both models."""
    pc_avail = evidence.patchcore is not None and evidence.patchcore.available
    un_avail = evidence.unet is not None and evidence.unet.available

    if not pc_avail and not un_avail:
        return ModelAgreementState.NO_MODELS_AVAILABLE
    if not pc_avail or not un_avail:
        return ModelAgreementState.PARTIAL_MODEL_UNAVAILABLE

    assert evidence.patchcore is not None and evidence.unet is not None
    pc_pos = bool(evidence.patchcore.is_anomaly)
    un_pos = bool(evidence.unet.has_defect_pixels)

    if pc_pos and un_pos:
        return ModelAgreementState.BOTH_DETECTED
    if pc_pos and not un_pos:
        return ModelAgreementState.PATCHCORE_ONLY_ANOMALY
    if not pc_pos and un_pos:
        return ModelAgreementState.UNET_ONLY_DEFECT
    return ModelAgreementState.NEITHER_DETECTED


def evaluate_model_agreement_rule(evidence: InspectionEvidence) -> Tuple[ModelAgreementState, RuleEvaluationRecord]:
    """Produces Rule C audit record alongside the explicit ModelAgreementState."""
    state = classify_model_agreement(evidence)
    disagreement_states = (
        ModelAgreementState.PATCHCORE_ONLY_ANOMALY,
        ModelAgreementState.UNET_ONLY_DEFECT,
    )
    unavailable_states = (
        ModelAgreementState.PARTIAL_MODEL_UNAVAILABLE,
        ModelAgreementState.NO_MODELS_AVAILABLE,
    )

    if state in unavailable_states:
        outcome = RuleOutcomeState.SKIPPED
        matched = False
        reason = f"Full two-model agreement could not be established ({state.value})."
    elif state in disagreement_states:
        outcome = RuleOutcomeState.TRIGGERED
        matched = True
        reason = f"Model disagreement observed ({state.value})."
    else:
        outcome = RuleOutcomeState.NOT_TRIGGERED
        matched = False
        reason = f"Models agree ({state.value})."

    return state, RuleEvaluationRecord(
        rule_id="rule_model_agreement",
        outcome=outcome,
        matched=matched,
        reason=reason,
        details={"agreement_state": state.value},
    )


def _needs_patchcore(rule: ConditionRuleConfig) -> bool:
    return rule.require_patchcore_anomaly is not None


def _needs_unet(rule: ConditionRuleConfig) -> bool:
    return any(
        (
            rule.require_unet_defect_pixels is not None,
            rule.min_component_count is not None,
            rule.max_component_count is not None,
            rule.min_area_ratio_pct is not None,
            rule.max_area_ratio_pct is not None,
            rule.min_largest_component_area_ratio_pct is not None,
            rule.max_largest_component_area_ratio_pct is not None,
        )
    )


def evaluate_condition_rule(
    rule: ConditionRuleConfig,
    *,
    evidence: InspectionEvidence,
    agreement: ModelAgreementState,
    target_disposition: QCDisposition,
) -> RuleEvaluationRecord:
    """Rule D: Evaluates a single explicitly configured policy predicate conservatively."""
    if not rule.enabled:
        return RuleEvaluationRecord(
            rule_id=rule.rule_id,
            outcome=RuleOutcomeState.SKIPPED,
            target_disposition=target_disposition,
            matched=False,
            reason=f"Rule '{rule.rule_id}' is explicitly disabled.",
        )

    if not rule.has_any_predicate():
        return RuleEvaluationRecord(
            rule_id=rule.rule_id,
            outcome=RuleOutcomeState.SKIPPED,
            target_disposition=target_disposition,
            matched=False,
            reason=f"Enabled rule '{rule.rule_id}' has no configured parameters (missing parameter).",
            details={"missing_parameter": True},
        )

    if _needs_patchcore(rule):
        if evidence.patchcore is None or not evidence.patchcore.available:
            return RuleEvaluationRecord(
                rule_id=rule.rule_id,
                outcome=RuleOutcomeState.SKIPPED,
                target_disposition=target_disposition,
                matched=False,
                reason=f"Rule '{rule.rule_id}' skipped: PatchCore evidence unavailable.",
                details={"missing_evidence": "patchcore"},
            )

    if _needs_unet(rule):
        if evidence.unet is None or not evidence.unet.available:
            return RuleEvaluationRecord(
                rule_id=rule.rule_id,
                outcome=RuleOutcomeState.SKIPPED,
                target_disposition=target_disposition,
                matched=False,
                reason=f"Rule '{rule.rule_id}' skipped: U-Net evidence unavailable.",
                details={"missing_evidence": "unet"},
            )
        if (
            (rule.min_largest_component_area_ratio_pct is not None or rule.max_largest_component_area_ratio_pct is not None)
            and evidence.unet.largest_component_area_ratio_pct is None
        ):
            return RuleEvaluationRecord(
                rule_id=rule.rule_id,
                outcome=RuleOutcomeState.SKIPPED,
                target_disposition=target_disposition,
                matched=False,
                reason=f"Rule '{rule.rule_id}' skipped: largest_component_area_ratio_pct unavailable.",
                details={"missing_evidence": "largest_component_area_ratio_pct"},
            )

    checks: List[Tuple[str, bool]] = []

    if rule.require_patchcore_anomaly is not None and evidence.patchcore is not None:
        checks.append(
            (
                f"patchcore.is_anomaly == {rule.require_patchcore_anomaly}",
                bool(evidence.patchcore.is_anomaly) is bool(rule.require_patchcore_anomaly),
            )
        )

    un = evidence.unet
    if un is not None and un.available:
        if rule.require_unet_defect_pixels is not None:
            checks.append(
                (
                    f"unet.has_defect_pixels == {rule.require_unet_defect_pixels}",
                    bool(un.has_defect_pixels) is bool(rule.require_unet_defect_pixels),
                )
            )
        if rule.min_component_count is not None and un.component_count is not None:
            checks.append(
                (
                    f"unet.component_count ({un.component_count}) >= {rule.min_component_count}",
                    un.component_count >= rule.min_component_count,
                )
            )
        if rule.max_component_count is not None and un.component_count is not None:
            checks.append(
                (
                    f"unet.component_count ({un.component_count}) <= {rule.max_component_count}",
                    un.component_count <= rule.max_component_count,
                )
            )
        if rule.min_area_ratio_pct is not None and un.defect_area_ratio_pct is not None:
            checks.append(
                (
                    f"unet.defect_area_ratio_pct ({un.defect_area_ratio_pct:.4f}) >= {rule.min_area_ratio_pct}",
                    un.defect_area_ratio_pct >= rule.min_area_ratio_pct,
                )
            )
        if rule.max_area_ratio_pct is not None and un.defect_area_ratio_pct is not None:
            checks.append(
                (
                    f"unet.defect_area_ratio_pct ({un.defect_area_ratio_pct:.4f}) <= {rule.max_area_ratio_pct}",
                    un.defect_area_ratio_pct <= rule.max_area_ratio_pct,
                )
            )
        if (
            rule.min_largest_component_area_ratio_pct is not None
            and un.largest_component_area_ratio_pct is not None
        ):
            checks.append(
                (
                    f"unet.largest_component_area_ratio_pct ({un.largest_component_area_ratio_pct:.4f}) >= {rule.min_largest_component_area_ratio_pct}",
                    un.largest_component_area_ratio_pct >= rule.min_largest_component_area_ratio_pct,
                )
            )
        if (
            rule.max_largest_component_area_ratio_pct is not None
            and un.largest_component_area_ratio_pct is not None
        ):
            checks.append(
                (
                    f"unet.largest_component_area_ratio_pct ({un.largest_component_area_ratio_pct:.4f}) <= {rule.max_largest_component_area_ratio_pct}",
                    un.largest_component_area_ratio_pct <= rule.max_largest_component_area_ratio_pct,
                )
            )

    if rule.trigger_on_agreement_states:
        allowed_strs = tuple(s.value for s in rule.trigger_on_agreement_states)
        checks.append(
            (
                f"model_agreement ({agreement.value}) in {allowed_strs}",
                agreement in rule.trigger_on_agreement_states,
            )
        )

    matched = bool(checks) and all(ok for _, ok in checks)
    passed_desc = [desc for desc, ok in checks if ok]
    failed_desc = [desc for desc, ok in checks if not ok]

    return RuleEvaluationRecord(
        rule_id=rule.rule_id,
        outcome=RuleOutcomeState.TRIGGERED if matched else RuleOutcomeState.NOT_TRIGGERED,
        target_disposition=target_disposition,
        matched=matched,
        reason=(
            f"Rule '{rule.rule_id}' matched ({'; '.join(passed_desc)})."
            if matched
            else f"Rule '{rule.rule_id}' did not match ({'; '.join(failed_desc)})."
        ),
        details={"checks": {desc: ok for desc, ok in checks}},
    )
