"""
Unit tests for Phase 6 severity scoring and quality decision engine.
Run with: python -m pytest tests/test_quality_engine.py -v (from backend/)
"""

import copy
import sys
from pathlib import Path
import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.quality.decision import (
    evaluate_quality_decision,
    load_decision_config,
    validate_decision_config,
)
from app.quality.severity import (
    classify_severity_level,
    combine_subscores,
    compute_confidence_score,
    compute_defect_type_score,
    compute_location_score,
    compute_size_score,
    is_component_border_touching,
    score_inspection_severity,
)


def _base_cfg() -> dict:
    return copy.deepcopy(load_decision_config())


def _sample_ml_data(
    *,
    pc_score: float = 55.0,
    pc_flag: bool = True,
    unet_flag: bool = True,
    unet_max_prob: float = 0.85,
    area_px: int = 1200,
    bbox: dict | None = None,
    centroid: dict | None = None,
    ood: bool = False,
    components: list | None = None,
) -> dict:
    if bbox is None and area_px > 0:
        bbox = {"xmin": 100, "ymin": 100, "xmax": 140, "ymax": 140}
    if centroid is None and area_px > 0:
        centroid = {"x": 120.0, "y": 120.0}
    if components is None:
        components = (
            [
                {
                    "area_px": area_px,
                    "area_percent": round((area_px / 65536.0) * 100.0, 4),
                    "bounding_box": bbox,
                    "centroid": centroid,
                    "max_prob": unet_max_prob,
                }
            ]
            if area_px > 0
            else []
        )
    return {
        "patchcore_score": pc_score,
        "patchcore_threshold": 41.9223,
        "patchcore_flag": pc_flag,
        "unet_max_prob": unet_max_prob,
        "unet_threshold": 0.40,
        "unet_flag": unet_flag,
        "mask_area_px": area_px,
        "mask_area_percent": round((area_px / 65536.0) * 100.0, 4),
        "processed_resolution": {"width": 256, "height": 256},
        "out_of_domain": ood,
        "out_of_domain_warning": "High OOD score" if ood else None,
        "components": components,
    }


def test_pdf_worked_example_exact_arithmetic():
    """
    Reproduce the PDF worked example in pdf_mode:
      size=85, location=90, defect_type=95, confidence=92
      0.30*85 + 0.25*90 + 0.25*95 + 0.20*92
      = 25.50 + 22.50 + 23.75 + 18.40
      = 90.15
    Explicitly verify it equals 90.15 (Critical) and NOT the PDF's printed typo '88'.
    """
    cfg = _base_cfg()
    score = combine_subscores(
        size_score=85.0,
        location_score=90.0,
        defect_type_score=95.0,
        confidence_score=92.0,
        mode="pdf_mode",
        cfg=cfg,
    )
    assert score == pytest.approx(90.15, abs=1e-4)
    assert score != 88.0
    assert classify_severity_level(score, cfg["severity_levels"]) == "Critical"


def test_guide_mode_excludes_confidence():
    """In guide_mode, severity = 0.40*Size + 0.30*Location + 0.30*DefectType (Confidence excluded)."""
    cfg = _base_cfg()
    s1 = combine_subscores(80.0, 70.0, 90.0, confidence_score=10.0, mode="guide_mode", cfg=cfg)
    s2 = combine_subscores(80.0, 70.0, 90.0, confidence_score=99.0, mode="guide_mode", cfg=cfg)
    expected = round(0.40 * 80.0 + 0.30 * 70.0 + 0.30 * 90.0, 2)  # 32 + 21 + 27 = 80.0
    assert s1 == pytest.approx(expected, abs=1e-4)
    assert s2 == pytest.approx(expected, abs=1e-4)


def test_edge_case_empty_mask_clean_pass():
    """Neither model flags + empty mask -> 0.0 severity, Low level, PASS decision, NO type_unknown trigger."""
    cfg = _base_cfg()
    ml = _sample_ml_data(pc_score=24.0, pc_flag=False, unet_flag=False, unet_max_prob=0.05, area_px=0)
    res = evaluate_quality_decision(ml, defect_type_label=None, cfg=cfg)
    assert res["severity_score"] == 0.0
    assert res["severity_level"] == "Low"
    assert res["final_decision"] == "PASS"
    assert res["type_unknown"] is False
    assert res["review_triggers"] == []


def test_edge_case_tiny_area_and_border_touching():
    """Tiny interior area scores small positive size; border-touching box sets flag & triggers REVIEW."""
    cfg = _base_cfg()
    tiny_size, tiny_pct = compute_size_score(1, 256, 256, cfg["size_curve"])
    assert tiny_size > 0.0
    assert tiny_pct == pytest.approx((1.0 / 65536.0) * 100.0, abs=1e-4)

    border_bbox = {"xmin": 4, "ymin": 110, "xmax": 25, "ymax": 130}
    assert is_component_border_touching(border_bbox, margin_px=4, image_width=256, image_height=256) is True

    ml = _sample_ml_data(
        pc_score=58.0,
        pc_flag=True,
        unet_flag=True,
        area_px=300,
        bbox=border_bbox,
        centroid={"x": 14.0, "y": 120.0},
    )
    res = evaluate_quality_decision(ml, defect_type_label="broken_small", cfg=cfg)
    assert res["border_touching"] is True
    assert "border_touching" in res["review_triggers"]
    assert res["final_decision"] == "REVIEW"


def test_edge_case_type_unknown_triggers_review_on_defect():
    """Detected defect without label uses unknown_default score and routes to REVIEW via type_unknown trigger."""
    cfg = _base_cfg()
    t_score, t_name, t_unk = compute_defect_type_score(None, cfg["defect_type_scores"])
    assert t_unk is True
    assert t_name == "type unknown"
    assert t_score == cfg["defect_type_scores"]["unknown_default"]

    ml = _sample_ml_data(pc_score=65.0, pc_flag=True, unet_flag=True, area_px=2500)
    res = evaluate_quality_decision(ml, defect_type_label=None, cfg=cfg)
    assert res["type_unknown"] is True
    assert "type_unknown" in res["review_triggers"]
    assert res["final_decision"] == "REVIEW"


def test_area_monotonicity_both_modes():
    """A larger defect area must never decrease severity score in either guide_mode or pdf_mode."""
    cfg = _base_cfg()
    areas = [0, 1, 50, 100, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000]
    for mode in ("guide_mode", "pdf_mode"):
        prev_score = -1.0
        for a in areas:
            ml = _sample_ml_data(
                pc_score=52.0,
                pc_flag=True,
                unet_flag=True,
                area_px=a,
                bbox={"xmin": 90, "ymin": 90, "xmax": 150, "ymax": 150},
                centroid={"x": 128.0, "y": 128.0},
            )
            sev = score_inspection_severity(ml, defect_type_label="broken_large", cfg=cfg, mode_override=mode)
            assert sev["severity_score"] >= prev_score, f"Monotonicity violated in {mode} at area={a}"
            prev_score = sev["severity_score"]


def test_multi_component_uses_highest_score():
    """Multiple components report per-component scores and inspection takes the max."""
    cfg = _base_cfg()
    ml = _sample_ml_data(
        pc_score=60.0,
        pc_flag=True,
        unet_flag=True,
        components=[
            {
                "area_px": 150,
                "area_percent": 0.23,
                "bounding_box": {"xmin": 20, "ymin": 20, "xmax": 35, "ymax": 35},
                "centroid": {"x": 27.0, "y": 27.0},
                "max_prob": 0.70,
            },
            {
                "area_px": 5000,
                "area_percent": 7.63,
                "bounding_box": {"xmin": 100, "ymin": 100, "xmax": 160, "ymax": 160},
                "centroid": {"x": 128.0, "y": 128.0},
                "max_prob": 0.95,
            },
        ],
    )
    sev = score_inspection_severity(ml, defect_type_label="broken_large", cfg=cfg)
    assert len(sev["components"]) == 2
    assert sev["severity_score"] == max(c["severity_score"] for c in sev["components"])
    assert sev["components"][1]["severity_score"] > sev["components"][0]["severity_score"]


def test_fail_severity_action_mapping_and_triggers():
    """Verify FAIL actions (Critical->REJECT, High->REWORK) and all 5 review triggers."""
    cfg = _base_cfg()
    # Critical FAIL -> REJECT (with known label, interior box, normal domain)
    ml_crit = _sample_ml_data(pc_score=66.0, pc_flag=True, unet_flag=True, area_px=6000)
    res_crit = evaluate_quality_decision(ml_crit, defect_type_label="broken_large", cfg=cfg)
    assert res_crit["severity_level"] == "Critical"
    assert res_crit["final_decision"] == "REJECT"

    # Borderline PatchCore -> triggers REVIEW even when both models pass
    ml_borderline = _sample_ml_data(pc_score=40.5, pc_flag=False, unet_flag=False, area_px=0)
    res_bl = evaluate_quality_decision(ml_borderline, defect_type_label=None, cfg=cfg)
    assert "borderline_patchcore" in res_bl["review_triggers"]
    assert res_bl["final_decision"] == "REVIEW"

    # Out of domain -> triggers REVIEW even on FAIL
    ml_ood = _sample_ml_data(pc_score=110.0, pc_flag=True, unet_flag=True, area_px=6000, ood=True)
    res_ood = evaluate_quality_decision(ml_ood, defect_type_label="broken_large", cfg=cfg)
    assert "out_of_domain" in res_ood["review_triggers"]
    assert res_ood["final_decision"] == "REVIEW"

    # Confidence bounds clipping in pdf_mode
    assert compute_confidence_score(10.0, cfg["confidence_normalization"]) == 0.0
    assert compute_confidence_score(100.0, cfg["confidence_normalization"]) == 100.0


def test_config_validation_rejects_bad_weights_and_curve():
    bad_w = _base_cfg()
    bad_w["guide_weights"]["size"] = 0.90
    with pytest.raises(ValueError, match="sum to 1.0"):
        validate_decision_config(bad_w)

    bad_c = _base_cfg()
    bad_c["size_curve"] = [[0.0, 0.0], [2.0, 80.0], [5.0, 60.0]]
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        validate_decision_config(bad_c)
