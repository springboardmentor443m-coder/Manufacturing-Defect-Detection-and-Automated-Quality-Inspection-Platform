"""Unit tests for OpenCV defect post-processing and quality-control rules."""

import numpy as np
import pytest

from app.services.quality_rules import (
    QualityRulesConfig,
    evaluate_quality_decision,
    get_min_component_area_px,
)


def test_quality_rules_pass():
    res = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=0.30,
        threshold=0.6342,
        defect_area_px=0,
        defect_area_pct=0.0,
        region_count=0,
    )
    assert res.decision == "PASS"


def test_quality_rules_conflicting_signals_route_to_review():
    res = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=0.75,
        threshold=0.6342,
        defect_area_px=0,
        defect_area_pct=0.0,
        region_count=0,
    )
    assert res.decision == "REVIEW"


def test_quality_rules_small_defect_review():
    res = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=0.80,
        threshold=0.6342,
        defect_area_px=120,
        defect_area_pct=0.18,
        region_count=1,
    )
    assert res.decision == "REVIEW"


def test_quality_rules_moderate_defect_rework():
    rules = QualityRulesConfig(review_max_area_pct=1.5, rework_max_area_pct=5.0)
    res = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=0.90,
        threshold=0.6342,
        defect_area_px=1800,
        defect_area_pct=2.75,
        region_count=1,
        rules=rules,
    )
    assert res.decision == "REWORK"


def test_quality_rules_large_defect_reject():
    rules = QualityRulesConfig(review_max_area_pct=1.5, rework_max_area_pct=5.0)
    res = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=1.10,
        threshold=0.6342,
        defect_area_px=5000,
        defect_area_pct=7.63,
        region_count=2,
        rules=rules,
    )
    assert res.decision == "REJECT"


def test_quality_rules_unsupported_category_manual_review():
    res = evaluate_quality_decision(
        category="cable",
        model_name="patchcore",
        anomaly_score=0.1,
        threshold=0.5,
        defect_area_px=0,
        defect_area_pct=0.0,
        region_count=0,
    )
    assert res.decision == "REVIEW"


def test_opencv_image_processing_outputs(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from app.core.config import settings
    from app.services.image_processing import process_defect_outputs

    monkeypatch.setattr(settings, "RESULTS_DIR", str(tmp_path / "results"))

    orig = np.full((256, 256, 3), 180, dtype=np.uint8)
    orig_path = tmp_path / "orig.png"
    cv2.imwrite(str(orig_path), orig)

    anomaly_map = np.zeros((256, 256), dtype=np.float32)
    anomaly_map[40:80, 50:90] = 0.9
    binary_mask = np.zeros((256, 256), dtype=np.uint8)
    binary_mask[40:80, 50:90] = 1

    out = process_defect_outputs("insp_test123", orig_path, anomaly_map, binary_mask)
    assert out.defect_area_px == 40 * 40
    assert out.region_count == 1
    assert len(out.bounding_boxes) == 1
    assert out.mask_path.exists()
    assert out.heatmap_path.exists()
    assert out.overlay_path.exists()


def test_connected_components_exact_pixel_areas_and_summation(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from app.core.config import settings
    from app.services.image_processing import process_defect_outputs

    monkeypatch.setattr(settings, "RESULTS_DIR", str(tmp_path / "results"))

    orig = np.full((64, 64, 3), 180, dtype=np.uint8)
    orig_path = tmp_path / "orig.png"
    cv2.imwrite(str(orig_path), orig)

    # Component 1: 7-pixel L-shaped cluster (previously undercounted by cv2.contourArea)
    # Component 2: 4-pixel 2x2 block
    # Component 3: 1 isolated pixel
    anomaly_map = np.zeros((64, 64), dtype=np.float32)
    binary_mask = np.zeros((64, 64), dtype=np.uint8)

    binary_mask[10:12, 10:13] = 1  # 6 px
    binary_mask[12, 10] = 1        # +1 px = 7 px
    binary_mask[30:32, 30:32] = 1  # 4 px
    binary_mask[50, 50] = 1        # 1 isolated px

    anomaly_map[binary_mask > 0] = 0.8

    out = process_defect_outputs("insp_multi", orig_path, anomaly_map, binary_mask)
    assert out.defect_area_px == 12
    assert out.region_count == 3
    assert [b.area_px for b in out.bounding_boxes] == [7, 4, 1]
    assert sum(b.area_px for b in out.bounding_boxes) == out.defect_area_px

    # Check isolated 1-pixel bounding box dimensions
    isolated = out.bounding_boxes[2]
    assert (isolated.x, isolated.y, isolated.width, isolated.height) == (50, 50, 1, 1)


def test_connected_components_empty_mask(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from app.core.config import settings
    from app.services.image_processing import process_defect_outputs

    monkeypatch.setattr(settings, "RESULTS_DIR", str(tmp_path / "results"))

    orig = np.full((64, 64, 3), 200, dtype=np.uint8)
    orig_path = tmp_path / "orig_empty.png"
    cv2.imwrite(str(orig_path), orig)

    anomaly_map = np.zeros((64, 64), dtype=np.float32)
    binary_mask = np.zeros((64, 64), dtype=np.uint8)

    out = process_defect_outputs("insp_empty", orig_path, anomaly_map, binary_mask)
    assert out.defect_area_px == 0
    assert out.defect_area_pct == 0.0
    assert out.region_count == 0
    assert out.bounding_boxes == []
    assert sum(b.area_px for b in out.bounding_boxes) == out.defect_area_px


def test_patchcore_below_threshold_zero_pixels_passes():
    res = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=0.4100,
        threshold=0.63421506,
        defect_area_px=0,
        defect_area_pct=0.0,
        region_count=0,
    )
    assert res.decision == "PASS"


def test_patchcore_below_threshold_121_pixels_passes():
    res = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=0.5144,
        threshold=0.63421506,
        defect_area_px=121,
        defect_area_pct=0.1846,
        region_count=2,
    )
    assert res.decision == "PASS"
    assert "below the image-level threshold" in res.reason
    assert "121 px" in res.reason


def test_patchcore_below_threshold_990_pixels_passes():
    res = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=0.5105,
        threshold=0.63421506,
        defect_area_px=990,
        defect_area_pct=1.5106,
        region_count=5,
    )
    assert res.decision == "PASS"
    assert "below the image-level threshold" in res.reason
    assert "990 px" in res.reason


def test_patchcore_at_or_above_threshold_preserves_anomaly_decisions():
    rules = QualityRulesConfig(review_max_area_pct=1.5, rework_max_area_pct=5.0)
    # Exactly at threshold with moderate defect -> REWORK
    res_rework = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=0.63421506,
        threshold=0.63421506,
        defect_area_px=1800,
        defect_area_pct=2.75,
        region_count=1,
        rules=rules,
    )
    assert res_rework.decision == "REWORK"

    # Above threshold with large defect -> REJECT
    res_reject = evaluate_quality_decision(
        category="bottle",
        model_name="patchcore",
        anomaly_score=0.95,
        threshold=0.63421506,
        defect_area_px=4500,
        defect_area_pct=6.87,
        region_count=2,
        rules=rules,
    )
    assert res_reject.decision == "REJECT"


def test_unet_decision_behaviour_unchanged():
    # Below image threshold (0.85) with mask pixels still routes to REVIEW for U-Net
    res_conflict = evaluate_quality_decision(
        category="bottle",
        model_name="unet",
        anomaly_score=0.51,
        threshold=0.85,
        defect_area_px=121,
        defect_area_pct=0.1846,
        region_count=1,
    )
    assert res_conflict.decision == "REVIEW"

    # Above threshold with small area routes to REVIEW with U-Net conservative note
    res_conservative = evaluate_quality_decision(
        category="bottle",
        model_name="unet",
        anomaly_score=0.92,
        threshold=0.85,
        defect_area_px=300,
        defect_area_pct=0.4578,
        region_count=1,
    )
    assert res_conservative.decision == "REVIEW"
    assert "U-Net conservative review" in res_conservative.reason


def test_min_component_area_filtering_removes_small_noise_and_recalculates(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from app.core.config import settings
    from app.services.image_processing import process_defect_outputs

    monkeypatch.setattr(settings, "RESULTS_DIR", str(tmp_path / "results"))

    orig = np.full((64, 64, 3), 180, dtype=np.uint8)
    orig_path = tmp_path / "orig_filter.png"
    cv2.imwrite(str(orig_path), orig)

    anomaly_map = np.zeros((64, 64), dtype=np.float32)
    binary_mask = np.zeros((64, 64), dtype=np.uint8)

    # Small noise components (< 10 px): 9 px and 2 px
    binary_mask[5:8, 5:8] = 1     # 9 px
    binary_mask[20, 20:22] = 1    # 2 px
    # Meaningful defect component (>= 10 px): 20 px
    binary_mask[35:39, 35:40] = 1  # 20 px
    anomaly_map[binary_mask > 0] = 0.85

    out = process_defect_outputs(
        "insp_filtered",
        orig_path,
        anomaly_map,
        binary_mask,
        min_component_area_px=10,
    )
    assert out.defect_area_px == 20
    assert out.region_count == 1
    assert [b.area_px for b in out.bounding_boxes] == [20]
    cleaned_mask_img = cv2.imread(str(out.mask_path), cv2.IMREAD_GRAYSCALE)
    assert int((cleaned_mask_img > 0).sum()) == 20


def test_get_min_component_area_px_scoped_to_tile_unet():
    assert get_min_component_area_px("tile", "unet") == 10
    assert get_min_component_area_px("tile", "patchcore") == 0
    assert get_min_component_area_px("bottle", "unet") == 0
    assert get_min_component_area_px("metal_nut", "unet") == 0


def test_metal_nut_unet_normal_sample_passes():
    res = evaluate_quality_decision(
        category="metal_nut",
        model_name="unet",
        anomaly_score=0.3077,
        threshold=0.50164753,
        defect_area_px=380,
        defect_area_pct=0.5798,
        region_count=48,
    )
    assert res.decision == "PASS"
    assert "normal-noise tolerance" in res.reason


def test_metal_nut_unet_below_threshold_above_tolerance_reviews():
    res = evaluate_quality_decision(
        category="metal_nut",
        model_name="unet",
        anomaly_score=0.3077,
        threshold=0.50164753,
        defect_area_px=1300,
        defect_area_pct=1.9836,
        region_count=12,
    )
    assert res.decision == "REVIEW"


def test_metal_nut_unet_bent_sample_rejects():
    res = evaluate_quality_decision(
        category="metal_nut",
        model_name="unet",
        anomaly_score=0.9984,
        threshold=0.50164753,
        defect_area_px=1475,
        defect_area_pct=2.2507,
        region_count=51,
    )
    assert res.decision == "REJECT"


def test_tile_unet_preserves_existing_decision_rules():
    # Tile U-Net below threshold with remaining pixels still routes to REVIEW (not Option A)
    res = evaluate_quality_decision(
        category="tile",
        model_name="unet",
        anomaly_score=0.40,
        threshold=0.68409260,
        defect_area_px=120,
        defect_area_pct=0.18,
        region_count=2,
    )
    assert res.decision == "REVIEW"
