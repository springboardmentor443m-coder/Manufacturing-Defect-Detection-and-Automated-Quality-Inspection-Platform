"""Focused tests for Phase 5C independent QC rule evaluators."""

from __future__ import annotations

from src.quality import (
    ConditionRuleConfig,
    InspectionEvidence,
    ModelAgreementState,
    PatchCoreEvidence,
    QCDisposition,
    RuleOutcomeState,
    UNetEvidence,
    classify_model_agreement,
    evaluate_condition_rule,
    evaluate_patchcore_rule,
    evaluate_unet_rule,
)


def _ev(
    *,
    pc_avail: bool = True,
    pc_anom: bool = False,
    un_avail: bool = True,
    un_has_px: bool = False,
    un_count: int = 0,
    un_pixels: int = 0,
    un_area_pct: float = 0.0,
    un_largest_pct: float = 0.0,
) -> InspectionEvidence:
    pc = (
        PatchCoreEvidence(
            category="bottle",
            available=True,
            anomaly_score=4.5 if pc_anom else 3.0,
            calibrated_threshold=3.9,
            is_anomaly=pc_anom,
            protocol="protocol_b",
        )
        if pc_avail
        else PatchCoreEvidence(category="bottle", available=False, failed=True, error_message="err")
    )
    un = (
        UNetEvidence(
            category="bottle",
            available=True,
            calibrated_pixel_threshold=0.60,
            has_defect_pixels=un_has_px,
            component_count=un_count,
            total_defect_pixels=un_pixels,
            defect_area_ratio_pct=un_area_pct,
            largest_component_pixels=un_pixels,
            largest_component_area_ratio_pct=un_largest_pct,
        )
        if un_avail
        else UNetEvidence(category="bottle", available=False, failed=True, error_message="err")
    )
    return InspectionEvidence(
        category="bottle",
        input_width=256,
        input_height=256,
        processed_width=256,
        processed_height=256,
        patchcore=pc,
        unet=un,
    )


def test_patchcore_and_unet_rules() -> None:
    rec_pc_pos = evaluate_patchcore_rule(_ev(pc_anom=True))
    assert rec_pc_pos.outcome == RuleOutcomeState.TRIGGERED and rec_pc_pos.matched is True

    rec_pc_neg = evaluate_patchcore_rule(_ev(pc_anom=False))
    assert rec_pc_neg.outcome == RuleOutcomeState.NOT_TRIGGERED and rec_pc_neg.matched is False

    rec_un_empty = evaluate_unet_rule(_ev(un_has_px=False, un_count=0, un_pixels=0, un_area_pct=0.0))
    assert rec_un_empty.outcome == RuleOutcomeState.NOT_TRIGGERED and rec_un_empty.matched is False

    rec_un_nonempty = evaluate_unet_rule(
        _ev(un_has_px=True, un_count=2, un_pixels=300, un_area_pct=0.45, un_largest_pct=0.30)
    )
    assert rec_un_nonempty.outcome == RuleOutcomeState.TRIGGERED and rec_un_nonempty.matched is True


def test_all_six_model_agreement_states() -> None:
    assert classify_model_agreement(_ev(pc_anom=True, un_has_px=True, un_count=1, un_pixels=50, un_area_pct=0.1)) == ModelAgreementState.BOTH_DETECTED
    assert classify_model_agreement(_ev(pc_anom=True, un_has_px=False)) == ModelAgreementState.PATCHCORE_ONLY_ANOMALY
    assert classify_model_agreement(_ev(pc_anom=False, un_has_px=True, un_count=1, un_pixels=50, un_area_pct=0.1)) == ModelAgreementState.UNET_ONLY_DEFECT
    assert classify_model_agreement(_ev(pc_anom=False, un_has_px=False)) == ModelAgreementState.NEITHER_DETECTED
    assert classify_model_agreement(_ev(pc_avail=False, un_avail=True)) == ModelAgreementState.PARTIAL_MODEL_UNAVAILABLE
    assert classify_model_agreement(_ev(pc_avail=False, un_avail=False)) == ModelAgreementState.NO_MODELS_AVAILABLE


def test_condition_rule_area_component_and_missing_model_guard() -> None:
    rule_area = ConditionRuleConfig(
        rule_id="synthetic_reject_area",
        enabled=True,
        min_area_ratio_pct=5.0,
        min_component_count=2,
    )
    ev_high = _ev(pc_anom=True, un_has_px=True, un_count=3, un_pixels=5000, un_area_pct=7.6, un_largest_pct=4.0)
    res_hit = evaluate_condition_rule(
        rule_area,
        evidence=ev_high,
        agreement=classify_model_agreement(ev_high),
        target_disposition=QCDisposition.REJECT,
    )
    assert res_hit.matched is True and res_hit.outcome == RuleOutcomeState.TRIGGERED

    # Missing U-Net evidence MUST NOT match a negative defect condition!
    rule_pass = ConditionRuleConfig(
        rule_id="synthetic_pass",
        enabled=True,
        require_patchcore_anomaly=False,
        require_unet_defect_pixels=False,
    )
    ev_missing_unet = _ev(pc_anom=False, un_avail=False)
    res_skip = evaluate_condition_rule(
        rule_pass,
        evidence=ev_missing_unet,
        agreement=classify_model_agreement(ev_missing_unet),
        target_disposition=QCDisposition.PASS,
    )
    assert res_skip.matched is False and res_skip.outcome == RuleOutcomeState.SKIPPED
