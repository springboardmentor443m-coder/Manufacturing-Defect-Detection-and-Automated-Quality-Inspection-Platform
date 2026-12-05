"""Comprehensive Phase 5C Section 10 fail-safe validation tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.inference.base import PatchCoreRawOutput, RunnerPrediction, UNetRawOutput
from src.inference.dispatcher import DispatchResult
from src.quality import (
    ConditionRuleConfig,
    DefectComponentEvidence,
    InspectionEvidence,
    InvalidQCEvidenceError,
    InvalidQCPolicyError,
    PatchCoreEvidence,
    QCCategoryMismatchError,
    QCDecisionEngine,
    QCDisposition,
    QCEvaluationError,
    QCOperationalStatus,
    QCPolicyConfig,
    QCPolicyNotFoundError,
    QCProtocolError,
    ReasonCode,
    UNetEvidence,
    evidence_from_phase5b,
    load_qc_policy,
)


def _configured_bottle_policy() -> QCPolicyConfig:
    return QCPolicyConfig(
        schema_version="1.0.0",
        policy_version="syn-1.0",
        category="bottle",
        policy_configured=True,
        approval_status="SYNTHETIC_TEST_POLICY",
        required_models=("patchcore", "unet"),
        reject_rule=ConditionRuleConfig(rule_id="r_rej", enabled=False),
        rework_rule=ConditionRuleConfig(rule_id="r_rwk", enabled=False),
        review_rule=ConditionRuleConfig(rule_id="r_rev", enabled=False),
        acceptance_rule=ConditionRuleConfig(
            rule_id="r_pass",
            enabled=True,
            require_patchcore_anomaly=False,
            require_unet_defect_pixels=False,
        ),
    )


def _make_dual_dispatch(*, pc_ok: bool = True, unet_ok: bool = True) -> DispatchResult:
    pc_pred = (
        RunnerPrediction(
            category="bottle",
            model_type="patchcore",
            artifact_sha256="a" * 64,
            protocol="protocol_b",
            inference_duration_ms=5.0,
            input_width=256,
            input_height=256,
            processed_width=256,
            processed_height=256,
            device="cpu",
            success=True,
            patchcore_output=PatchCoreRawOutput(
                category="bottle",
                protocol="protocol_b",
                score_space="unbounded_euclidean_knn_distance",
                anomaly_score=3.1,
                calibrated_threshold=3.9,
                is_anomaly=False,
                confidence_margin=-0.8,
                anomaly_map=np.full((256, 256), 3.1, dtype=np.float32),
                calibration_protocol="protocol_b_supervised_unet",
                artifact_sha256="a" * 64,
            ),
        )
        if pc_ok
        else None
    )
    un_pred = (
        RunnerPrediction(
            category="bottle",
            model_type="unet",
            artifact_sha256="b" * 64,
            protocol=None,
            inference_duration_ms=8.0,
            input_width=256,
            input_height=256,
            processed_width=256,
            processed_height=256,
            device="cpu",
            success=True,
            unet_output=UNetRawOutput(
                category="bottle",
                score_space="sigmoid_pixel_probability",
                probability_map=np.zeros((256, 256), dtype=np.float32),
                binary_mask=np.zeros((256, 256), dtype=np.uint8),
                calibrated_threshold=0.60,
                threshold_source="calibrated",
                predicted_defect_pixels=0,
                predicted_defect_area_pct=0.0,
                max_probability=0.0,
                mean_probability=0.0,
                checkpoint_sha256="b" * 64,
            ),
        )
        if unet_ok
        else None
    )
    errs = {}
    if not pc_ok:
        errs["patchcore"] = "PatchCore execution failed"
    if not unet_ok:
        errs["unet"] = "U-Net execution failed"
    return DispatchResult(
        category="bottle",
        mode="dual",
        protocol="protocol_b",
        status="PARTIAL_FAILURE" if errs else "COMPLETED",
        success=not errs,
        partial_failure=bool(errs),
        device="cpu",
        input_width=256,
        input_height=256,
        processed_width=256,
        processed_height=256,
        total_duration_ms=10.0,
        patchcore_prediction=pc_pred,
        unet_prediction=un_pred,
        errors=errs,
    )


def test_fail_safe_model_failures_partial_and_missing_outputs() -> None:
    engine = QCDecisionEngine()
    pol = _configured_bottle_policy()

    # PatchCore failure / missing
    res_pc_fail = engine.evaluate(evidence_from_phase5b(_make_dual_dispatch(pc_ok=False, unet_ok=True)), pol)
    assert res_pc_fail.disposition == QCDisposition.UNDECIDED
    assert ReasonCode.PARTIAL_INFERENCE_FAILURE in res_pc_fail.reason_codes
    assert ReasonCode.QC_ACCEPTANCE_CONDITIONS_MET not in res_pc_fail.reason_codes

    # U-Net failure / missing
    res_un_fail = engine.evaluate(evidence_from_phase5b(_make_dual_dispatch(pc_ok=True, unet_ok=False)), pol)
    assert res_un_fail.disposition == QCDisposition.UNDECIDED
    assert ReasonCode.REQUIRED_MODEL_UNAVAILABLE in res_un_fail.reason_codes

    # Both models failed
    res_both = engine.evaluate(evidence_from_phase5b(_make_dual_dispatch(pc_ok=False, unet_ok=False)), pol)
    assert res_both.disposition == QCDisposition.UNDECIDED
    assert res_both.operational_status == QCOperationalStatus.ERROR
    assert ReasonCode.ALL_MODELS_UNAVAILABLE in res_both.reason_codes

    # Empty segmentation mask + PatchCore negative behaves predictably (PASS under synthetic acceptance)
    res_empty_ok = engine.evaluate(evidence_from_phase5b(_make_dual_dispatch(pc_ok=True, unet_ok=True)), pol)
    assert res_empty_ok.disposition == QCDisposition.PASS


def test_fail_safe_numeric_mask_geometry_and_metadata_invariants() -> None:
    # Non-finite anomaly score
    with pytest.raises(InvalidQCEvidenceError):
        PatchCoreEvidence(
            category="bottle",
            available=True,
            anomaly_score=float("nan"),
            calibrated_threshold=3.9,
            is_anomaly=False,
        )

    # Non-finite probability map via adapter
    d_nan_prob = _make_dual_dispatch(pc_ok=True, unet_ok=True)
    bad_prob = np.zeros((256, 256), dtype=np.float32)
    bad_prob[0, 0] = float("inf")
    object.__setattr__(d_nan_prob.unet_prediction.unet_output, "probability_map", bad_prob)  # type: ignore[union-attr]
    with pytest.raises(InvalidQCEvidenceError):
        evidence_from_phase5b(d_nan_prob)

    # Invalid binary mask via adapter
    d_bad_mask = _make_dual_dispatch(pc_ok=True, unet_ok=True)
    bad_mask = np.full((256, 256), 2, dtype=np.uint8)
    object.__setattr__(d_bad_mask.unet_prediction.unet_output, "binary_mask", bad_mask)  # type: ignore[union-attr]
    with pytest.raises(InvalidQCEvidenceError):
        evidence_from_phase5b(d_bad_mask)

    # Invalid component geometry
    with pytest.raises(InvalidQCEvidenceError):
        DefectComponentEvidence(
            component_id=0,
            bbox=(50, 50, 10, 60),
            centroid=(20.0, 55.0),
            pixel_area=10,
            area_ratio_pct=0.1,
        )

    # Inconsistent UNet metadata (has_defect_pixels=False with positive pixels)
    with pytest.raises(InvalidQCEvidenceError):
        UNetEvidence(
            category="bottle",
            available=True,
            calibrated_pixel_threshold=0.60,
            has_defect_pixels=False,
            component_count=0,
            total_defect_pixels=5,
            defect_area_ratio_pct=0.01,
        )

    # Category mismatch inside InspectionEvidence
    with pytest.raises(QCCategoryMismatchError):
        InspectionEvidence(
            category="bottle",
            input_width=256,
            input_height=256,
            processed_width=256,
            processed_height=256,
            patchcore=PatchCoreEvidence(
                category="tile",
                available=True,
                anomaly_score=3.0,
                calibrated_threshold=4.8,
                is_anomaly=False,
                protocol="protocol_b",
            ),
        )

    # Unknown model protocol
    with pytest.raises(QCProtocolError):
        PatchCoreEvidence(
            category="bottle",
            available=True,
            anomaly_score=3.0,
            calibrated_threshold=3.9,
            is_anomaly=False,
            protocol="protocol_x",
        )


def test_fail_safe_policy_errors_and_internal_exceptions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = QCDecisionEngine()

    # Missing category policy YAML
    with pytest.raises(QCPolicyNotFoundError):
        load_qc_policy("bottle", policy_dir=tmp_path)

    # Invalid policy schema
    (tmp_path / "bottle.yaml").write_text("not_a_valid_policy: true\n", encoding="utf-8")
    with pytest.raises(InvalidQCPolicyError):
        load_qc_policy("bottle", policy_dir=tmp_path)

    # Missing parameter inside enabled rule -> fails closed to UNDECIDED
    pol_missing_param = QCPolicyConfig(
        schema_version="1.0.0",
        policy_version="syn-missing",
        category="bottle",
        policy_configured=True,
        approval_status="SYNTHETIC_TEST_POLICY",
        required_models=("patchcore", "unet"),
        reject_rule=ConditionRuleConfig(rule_id="r_rej", enabled=False),
        rework_rule=ConditionRuleConfig(rule_id="r_rwk", enabled=False),
        review_rule=ConditionRuleConfig(rule_id="r_rev", enabled=False),
        acceptance_rule=ConditionRuleConfig(rule_id="r_pass_empty", enabled=True),
    )
    ev_clean = evidence_from_phase5b(_make_dual_dispatch(pc_ok=True, unet_ok=True))
    res_missing_p = engine.evaluate(ev_clean, pol_missing_param)
    assert res_missing_p.disposition == QCDisposition.UNDECIDED
    assert res_missing_p.operational_status == QCOperationalStatus.DEGRADED_UNDECIDED
    assert ReasonCode.POLICY_PARAMETER_MISSING in res_missing_p.reason_codes

    # Unexpected internal exception surfaces as QCEvaluationError without secret leakage
    def _boom(*args, **kwargs):
        raise RuntimeError("unexpected internal crash")

    monkeypatch.setattr(engine, "_evaluate_internal", _boom)
    with pytest.raises(QCEvaluationError):
        engine.evaluate(ev_clean, _configured_bottle_policy())
