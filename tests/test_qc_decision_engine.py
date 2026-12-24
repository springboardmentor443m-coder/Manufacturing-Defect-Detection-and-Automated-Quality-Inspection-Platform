"""Focused tests for Phase 5C deterministic precedence, isolation, and immutability."""

from __future__ import annotations

from src.quality import (
    ConditionRuleConfig,
    InspectionEvidence,
    ModelAgreementState,
    PatchCoreEvidence,
    QCCategoryMismatchError,
    QCDecisionEngine,
    QCDisposition,
    QCOperationalStatus,
    QCPolicyConfig,
    ReasonCode,
    UNetEvidence,
)

import pytest


def _synthetic_policy(category: str = "bottle", *, configured: bool = True) -> QCPolicyConfig:
    """Builds a clearly labeled synthetic test policy (NOT a manufacturing standard)."""
    return QCPolicyConfig(
        schema_version="1.0.0",
        policy_version="test-synthetic-1.0",
        category=category,
        policy_configured=configured,
        approval_status="SYNTHETIC_TEST_POLICY" if configured else "UNAPPROVED_PENDING_ORG_SPEC",
        required_models=("patchcore", "unet"),
        on_disagreement_disposition=QCDisposition.REVIEW,
        reject_rule=ConditionRuleConfig(
            rule_id="syn_reject",
            enabled=configured,
            min_area_ratio_pct=5.0 if configured else None,
        ),
        rework_rule=ConditionRuleConfig(
            rule_id="syn_rework",
            enabled=configured,
            require_unet_defect_pixels=True if configured else None,
            max_area_ratio_pct=4.99 if configured else None,
            min_area_ratio_pct=0.5 if configured else None,
        ),
        review_rule=ConditionRuleConfig(
            rule_id="syn_review",
            enabled=configured,
            trigger_on_agreement_states=(
                (ModelAgreementState.PATCHCORE_ONLY_ANOMALY, ModelAgreementState.UNET_ONLY_DEFECT)
                if configured
                else ()
            ),
        ),
        acceptance_rule=ConditionRuleConfig(
            rule_id="syn_pass",
            enabled=configured,
            require_patchcore_anomaly=False if configured else None,
            require_unet_defect_pixels=False if configured else None,
        ),
    )


def _ev(
    category: str = "bottle",
    *,
    pc_avail: bool = True,
    pc_anom: bool = False,
    un_avail: bool = True,
    un_has_px: bool = False,
    un_area_pct: float = 0.0,
    un_pixels: int = 0,
    un_count: int = 0,
) -> InspectionEvidence:
    return InspectionEvidence(
        category=category,
        input_width=256,
        input_height=256,
        processed_width=256,
        processed_height=256,
        patchcore=PatchCoreEvidence(
            category=category,
            available=pc_avail,
            failed=not pc_avail,
            anomaly_score=(4.6 if pc_anom else 3.1) if pc_avail else None,
            calibrated_threshold=3.8991 if pc_avail else None,
            is_anomaly=pc_anom if pc_avail else None,
            protocol="protocol_b" if pc_avail else None,
        ),
        unet=UNetEvidence(
            category=category,
            available=un_avail,
            failed=not un_avail,
            calibrated_pixel_threshold=0.60 if un_avail else None,
            has_defect_pixels=un_has_px if un_avail else None,
            component_count=un_count if un_avail else None,
            total_defect_pixels=un_pixels if un_avail else None,
            defect_area_ratio_pct=un_area_pct if un_avail else None,
        ),
    )


def test_deterministic_precedence_outcomes() -> None:
    engine = QCDecisionEngine()
    pol = _synthetic_policy("bottle", configured=True)
    ts = "2026-12-05T07:05:00+00:00"

    # 1. Critical reject overrides rework/review even if disagreement exists
    d_rej = engine.evaluate(
        _ev(pc_anom=False, un_has_px=True, un_area_pct=6.5, un_pixels=4200, un_count=1),
        pol,
        timestamp_utc=ts,
    )
    assert d_rej.disposition == QCDisposition.REJECT
    assert ReasonCode.CRITICAL_REJECTION_RULE_TRIGGERED in d_rej.reason_codes

    # 2. Rework overrides disagreement review when below critical threshold
    d_rwk = engine.evaluate(
        _ev(pc_anom=True, un_has_px=True, un_area_pct=1.5, un_pixels=980, un_count=1),
        pol,
        timestamp_utc=ts,
    )
    assert d_rwk.disposition == QCDisposition.REWORK
    assert ReasonCode.REWORK_RULE_TRIGGERED in d_rwk.reason_codes

    # 3. Disagreement -> REVIEW
    d_rev = engine.evaluate(_ev(pc_anom=True, un_has_px=False), pol, timestamp_utc=ts)
    assert d_rev.disposition == QCDisposition.REVIEW
    assert d_rev.model_agreement == ModelAgreementState.PATCHCORE_ONLY_ANOMALY
    assert ReasonCode.MODEL_DISAGREEMENT in d_rev.reason_codes

    # 4. Acceptance conditions -> PASS (plus bit-exact determinism verification)
    ev_good = _ev(pc_anom=False, un_has_px=False)
    ev_snap = ev_good.model_dump()
    d_pass_1 = engine.evaluate(ev_good, pol, timestamp_utc=ts)
    d_pass_2 = engine.evaluate(ev_good, pol, timestamp_utc=ts)
    assert d_pass_1.disposition == QCDisposition.PASS
    assert ReasonCode.QC_ACCEPTANCE_CONDITIONS_MET in d_pass_1.reason_codes
    assert d_pass_1.to_dict() == d_pass_2.to_dict()
    assert ev_good.model_dump() == ev_snap

    # 5. Small defect below rework min (0.1% < 0.5%) triggers neither reject/rework/review/pass -> UNDECIDED
    d_inc = engine.evaluate(
        _ev(pc_anom=True, un_has_px=True, un_area_pct=0.1, un_pixels=65, un_count=1),
        pol,
        timestamp_utc=ts,
    )
    assert d_inc.disposition == QCDisposition.UNDECIDED
    assert ReasonCode.INSUFFICIENT_EVIDENCE in d_inc.reason_codes

    # 6. Unconfigured policy -> UNDECIDED
    d_unc = engine.evaluate(ev_good, _synthetic_policy("bottle", configured=False), timestamp_utc=ts)
    assert d_unc.disposition == QCDisposition.UNDECIDED
    assert d_unc.operational_status == QCOperationalStatus.POLICY_UNCONFIGURED


def test_cross_category_policy_isolation_and_required_model_gates() -> None:
    engine = QCDecisionEngine()

    with pytest.raises(QCCategoryMismatchError):
        engine.evaluate(_ev("metal_nut"), _synthetic_policy("bottle"))

    with pytest.raises(QCCategoryMismatchError):
        engine.evaluate(_ev("tile"), _synthetic_policy("metal_nut"))

    # Missing required model -> UNDECIDED
    d_missing = engine.evaluate(_ev(un_avail=False), _synthetic_policy("bottle"))
    assert d_missing.disposition == QCDisposition.UNDECIDED
    assert d_missing.operational_status == QCOperationalStatus.MODEL_UNAVAILABLE
    assert ReasonCode.REQUIRED_MODEL_UNAVAILABLE in d_missing.reason_codes

    # Both unavailable -> UNDECIDED (ERROR)
    d_both = engine.evaluate(_ev(pc_avail=False, un_avail=False), _synthetic_policy("bottle"))
    assert d_both.disposition == QCDisposition.UNDECIDED
    assert d_both.operational_status == QCOperationalStatus.ERROR
