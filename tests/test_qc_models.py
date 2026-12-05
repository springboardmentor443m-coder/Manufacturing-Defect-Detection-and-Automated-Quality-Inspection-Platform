"""Focused tests for Phase 5C QC Pydantic models, strict YAML schemas, and Phase 5B adapter."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml
from pydantic import ValidationError

from src.inference.base import PatchCoreRawOutput, RunnerPrediction, UNetRawOutput
from src.inference.dispatcher import DispatchResult
from src.postprocessing import DefectPostProcessor
from src.quality import (
    DefectComponentEvidence,
    InspectionEvidence,
    InvalidQCEvidenceError,
    InvalidQCPolicyError,
    PatchCoreEvidence,
    QCCategoryMismatchError,
    QCDecisionEngine,
    QCDisposition,
    QCOperationalStatus,
    QCPolicyConfig,
    QCPolicyNotFoundError,
    QCProtocolError,
    ReasonCode,
    UNetEvidence,
    evidence_from_phase5b,
    load_qc_policy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
QUALITY_DIR = REPO_ROOT / "configs" / "quality"


def test_repo_quality_yamls_parse_unconfigured_and_strict() -> None:
    for cat in ("bottle", "metal_nut", "tile"):
        pol = load_qc_policy(cat, policy_dir=QUALITY_DIR)
        assert pol.category == cat
        assert pol.policy_configured is False
        assert pol.approval_status == "UNAPPROVED_PENDING_ORG_SPEC"
        assert pol.required_models == ("patchcore", "unet")

    with pytest.raises(QCPolicyNotFoundError):
        load_qc_policy("bottle", policy_dir=REPO_ROOT / "nonexistent_dir")


def test_strict_schema_rejects_unknown_fields_and_bad_enums(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bottle.yaml"
    bad_yaml.write_text(
        yaml.safe_dump(
            {
                "schema_version": "1.0.0",
                "policy_version": "1.0.0",
                "category": "bottle",
                "policy_configured": False,
                "approval_status": "UNAPPROVED_PENDING_ORG_SPEC",
                "required_models": ["patchcore"],
                "unexpected_field": 123,
                "reject_rule": {"rule_id": "r1", "enabled": False},
                "rework_rule": {"rule_id": "r2", "enabled": False},
                "review_rule": {"rule_id": "r3", "enabled": False},
                "acceptance_rule": {"rule_id": "r4", "enabled": False},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(InvalidQCPolicyError):
        load_qc_policy("bottle", policy_dir=tmp_path)

    with pytest.raises(ValueError):
        QCDisposition("CERTIFIED_GOOD")

    from src.quality import ConditionRuleConfig

    with pytest.raises(ValidationError):
        ConditionRuleConfig(rule_id="r", enabled=False, trigger_on_agreement_states=("NOT_A_STATE",))  # type: ignore[arg-type]

    with pytest.raises(InvalidQCEvidenceError):
        PatchCoreEvidence(
            category="bottle",
            available=True,
            anomaly_score=3.5,
            calibrated_threshold=3.9,
            is_anomaly=False,
            score_space="calibrated_probability",
        )


def test_phase5b_adapter_and_json_serialization() -> None:
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[20:40, 20:40] = 1
    prob = np.zeros((256, 256), dtype=np.float32)
    prob[20:40, 20:40] = 0.85
    amap = np.full((256, 256), 4.6, dtype=np.float32)

    pp_res = DefectPostProcessor().process_unet_mask(mask, original_size=(512, 512))
    dispatch_res = DispatchResult(
        category="bottle",
        mode="dual",
        protocol="protocol_b",
        status="COMPLETED",
        success=True,
        partial_failure=False,
        device="cpu",
        input_width=512,
        input_height=512,
        processed_width=256,
        processed_height=256,
        total_duration_ms=25.0,
        patchcore_duration_ms=10.0,
        unet_duration_ms=15.0,
        patchcore_prediction=RunnerPrediction(
            category="bottle",
            model_type="patchcore",
            artifact_sha256="a" * 64,
            protocol="protocol_b",
            inference_duration_ms=10.0,
            input_width=512,
            input_height=512,
            processed_width=256,
            processed_height=256,
            device="cpu",
            success=True,
            patchcore_output=PatchCoreRawOutput(
                category="bottle",
                protocol="protocol_b",
                score_space="unbounded_euclidean_knn_distance",
                anomaly_score=4.6,
                calibrated_threshold=3.8991,
                is_anomaly=True,
                confidence_margin=0.7009,
                anomaly_map=amap,
                calibration_protocol="protocol_b_supervised_unet",
                artifact_sha256="a" * 64,
            ),
        ),
        unet_prediction=RunnerPrediction(
            category="bottle",
            model_type="unet",
            artifact_sha256="b" * 64,
            protocol=None,
            inference_duration_ms=15.0,
            input_width=512,
            input_height=512,
            processed_width=256,
            processed_height=256,
            device="cpu",
            success=True,
            unet_output=UNetRawOutput(
                category="bottle",
                score_space="sigmoid_pixel_probability",
                probability_map=prob,
                binary_mask=mask,
                calibrated_threshold=0.60,
                threshold_source="calibrated",
                predicted_defect_pixels=400,
                predicted_defect_area_pct=(400 / 65536) * 100.0,
                max_probability=0.85,
                mean_probability=0.01,
                checkpoint_sha256="b" * 64,
            ),
        ),
    )

    evidence = evidence_from_phase5b(dispatch_res, pp_res)
    assert evidence.category == "bottle"
    assert evidence.patchcore is not None and evidence.patchcore.available is True
    assert evidence.unet is not None and evidence.unet.component_count == 1
    assert evidence.unet.largest_component_pixels == 400

    policy = load_qc_policy("bottle", policy_dir=QUALITY_DIR)
    decision = QCDecisionEngine().evaluate(evidence, policy, timestamp_utc="2026-12-05T07:00:00+00:00")
    assert decision.disposition == QCDisposition.UNDECIDED
    assert decision.operational_status == QCOperationalStatus.POLICY_UNCONFIGURED
    assert ReasonCode.QC_POLICY_UNCONFIGURED in decision.reason_codes

    payload = decision.to_dict()
    encoded = json.dumps(payload)
    assert "QC_POLICY_UNCONFIGURED" in encoded
    assert "2026-12-05T07:00:00+00:00" == payload["decided_at_utc"]
