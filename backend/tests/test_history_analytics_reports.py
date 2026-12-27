"""Tests for SQLite persistence, history filtering, analytics aggregation, and reports."""

import json

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.api.routes.analytics import get_analytics_overview
from app.api.routes.inspections import delete_inspection, list_inspections
from app.database.database import Base
from app.database.models import InspectionRecord
from app.services.report_service import build_html_report, build_json_report


def _make_memory_db():
    engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=engine)
    Session = sessionmaker(bind=engine)
    return Session()


def test_history_analytics_and_reports(tmp_path):
    db = _make_memory_db()

    orig = tmp_path / "orig.png"
    overlay = tmp_path / "overlay.png"
    orig.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    overlay.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    rec1 = InspectionRecord(
        id="insp_001",
        category="bottle",
        model_name="patchcore",
        model_version="bottle-resnet18-v1",
        anomaly_score=0.31,
        defect_area_px=0,
        defect_area_pct=0.0,
        region_count=0,
        bounding_boxes_json="[]",
        decision="PASS",
        decision_reason="No defect detected.",
        inference_time_ms=42.5,
        original_filename="normal_bottle.png",
        original_image_path=str(orig),
        mask_path=str(orig),
        heatmap_path=str(orig),
        overlay_path=str(overlay),
    )
    rec2 = InspectionRecord(
        id="insp_002",
        category="bottle",
        model_name="patchcore",
        model_version="bottle-resnet18-v1",
        anomaly_score=0.92,
        defect_area_px=3800,
        defect_area_pct=5.79,
        region_count=1,
        bounding_boxes_json=json.dumps([{"x": 10, "y": 20, "width": 60, "height": 64, "area_px": 3800}]),
        decision="REJECT",
        decision_reason="Large defect detected.",
        inference_time_ms=45.0,
        original_filename="broken_bottle.png",
        original_image_path=str(orig),
        mask_path=str(orig),
        heatmap_path=str(orig),
        overlay_path=str(overlay),
    )
    db.add_all([rec1, rec2])
    db.commit()

    # History filtering
    common = dict(
        decision=None,
        category=None,
        model_name=None,
        search=None,
        date_from=None,
        date_to=None,
        sort_by="created_at",
        sort_order="desc",
        page=1,
        page_size=20,
        db=db,
    )
    all_items = list_inspections(**common)
    assert all_items.total == 2

    rejects = list_inspections(**{**common, "decision": "REJECT"})
    assert rejects.total == 1
    assert rejects.items[0].id == "insp_002"

    searched = list_inspections(**{**common, "search": "normal_bottle"})
    assert searched.total == 1
    assert searched.items[0].id == "insp_001"

    # Analytics aggregation
    overview = get_analytics_overview(db=db)
    assert overview.total_inspections == 2
    assert overview.passed_count == 1
    assert overview.reject_count == 1
    assert overview.defect_detection_rate == 50.0
    assert len(overview.daily_counts) == 1
    assert overview.model_usage[0].model_name == "patchcore"

    # Reports
    json_rep = build_json_report(rec2)
    assert json_rep["inspection_id"] == "insp_002"
    assert json_rep["decision"] == "REJECT"
    assert len(json_rep["limitations"]) >= 1

    html_rep = build_html_report(rec2)
    assert "insp_002" in html_rep
    assert "data:image/png;base64," in html_rep
    assert "Important Limitations" in html_rep

    # Filtered analytics
    filtered_ov = get_analytics_overview(decision="REJECT", db=db)
    assert filtered_ov.total_inspections == 1
    assert filtered_ov.reject_count == 1
    assert filtered_ov.passed_count == 0


def test_delete_inspection_cleans_only_unshared_files(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from app.core.config import settings

    db = _make_memory_db()
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(settings, "RESULTS_DIR", str(results_dir))

    orig1 = tmp_path / "insp_a.png"
    orig2 = tmp_path / "insp_b.png"
    orig1.write_bytes(b"img1")
    orig2.write_bytes(b"img2")

    res_dir1 = results_dir / "insp_a"
    res_dir2 = results_dir / "insp_b"
    res_dir1.mkdir()
    res_dir2.mkdir()
    mask1 = res_dir1 / "mask.png"
    heatmap1 = res_dir1 / "heatmap.png"
    overlay1 = res_dir1 / "overlay.png"
    mask2 = res_dir2 / "mask.png"
    for f in (mask1, heatmap1, overlay1, mask2):
        f.write_bytes(b"artifact")

    rec_a = InspectionRecord(
        id="insp_a",
        category="bottle",
        model_name="patchcore",
        model_version="v1",
        anomaly_score=0.2,
        defect_area_px=0,
        defect_area_pct=0.0,
        region_count=0,
        bounding_boxes_json="[]",
        decision="PASS",
        decision_reason="Clean",
        inference_time_ms=20.0,
        original_filename="a.png",
        original_image_path=str(orig1),
        mask_path=str(mask1),
        heatmap_path=str(heatmap1),
        overlay_path=str(overlay1),
    )
    rec_b = InspectionRecord(
        id="insp_b",
        category="bottle",
        model_name="unet",
        model_version="v1",
        anomaly_score=0.8,
        defect_area_px=500,
        defect_area_pct=1.2,
        region_count=1,
        bounding_boxes_json="[]",
        decision="REJECT",
        decision_reason="Defect",
        inference_time_ms=30.0,
        original_filename="b.png",
        original_image_path=str(orig2),
        mask_path=str(mask2),
        heatmap_path=str(mask2),
        overlay_path=str(mask2),
    )
    db.add_all([rec_a, rec_b])
    db.commit()

    res = delete_inspection("insp_a", db=db)
    assert res == {"status": "deleted", "id": "insp_a"}
    assert db.get(InspectionRecord, "insp_a") is None
    assert not orig1.exists()
    assert not res_dir1.exists()

    # Other inspection's record and files remain untouched
    assert db.get(InspectionRecord, "insp_b") is not None
    assert orig2.exists()
    assert mask2.exists()

    # Deleting nonexistent inspection raises 404
    try:
        delete_inspection("insp_missing", db=db)
        assert False, "Expected 404 HTTPException"
    except HTTPException as exc:
        assert exc.status_code == 404

    # Deleting record whose files are already missing succeeds safely
    orig2.unlink()
    res2 = delete_inspection("insp_b", db=db)
    assert res2 == {"status": "deleted", "id": "insp_b"}


def test_html_report_region_terminology_for_metal_nut_pass_reject_and_others(tmp_path):
    from datetime import datetime, timezone

    img = tmp_path / "img.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")

    base_kwargs = dict(
        created_at=datetime.now(timezone.utc),
        model_version="metal_nut-unet-v1",
        inference_time_ms=25.0,
        original_filename="sample.png",
        original_image_path=str(img),
        mask_path=str(img),
        heatmap_path=str(img),
        overlay_path=str(img),
    )

    # 1. Metal Nut U-Net PASS with candidate pixels
    rec_pass = InspectionRecord(
        id="insp_mn_pass",
        category="metal_nut",
        model_name="unet",
        anomaly_score=0.3077,
        defect_area_px=380,
        defect_area_pct=0.58,
        region_count=48,
        bounding_boxes_json=json.dumps([{"x": 10, "y": 10, "width": 8, "height": 10, "area_px": 76}]),
        decision="PASS",
        decision_reason="Within normal-noise tolerance.",
        **base_kwargs,
    )
    html_pass = build_html_report(rec_pass)
    assert "Pixel-Level Anomaly Candidates (48)" in html_pass
    assert "Candidate Pixel Coverage" in html_pass
    assert "not considered actionable defects" in html_pass
    assert "380 px (0.58%)" in html_pass
    assert build_json_report(rec_pass)["region_count"] == 48

    # 2. Metal Nut U-Net REJECT
    rec_reject = InspectionRecord(
        id="insp_mn_reject",
        category="metal_nut",
        model_name="unet",
        anomaly_score=0.9984,
        defect_area_px=1475,
        defect_area_pct=2.25,
        region_count=51,
        bounding_boxes_json=json.dumps([{"x": 20, "y": 30, "width": 40, "height": 40, "area_px": 1254}]),
        decision="REJECT",
        decision_reason="Score exceeds threshold.",
        **base_kwargs,
    )
    html_reject = build_html_report(rec_reject)
    assert "Detected Defect Regions (51)" in html_reject

    # 3. REVIEW report
    rec_review = InspectionRecord(
        id="insp_review",
        category="bottle",
        model_name="unet",
        anomaly_score=0.70,
        defect_area_px=100,
        defect_area_pct=0.15,
        region_count=2,
        bounding_boxes_json="[]",
        decision="REVIEW",
        decision_reason="Needs manual review.",
        **base_kwargs,
    )
    html_review = build_html_report(rec_review)
    assert "Regions Requiring Review (2)" in html_review
    assert "requires manual inspection" in html_review

    # 4. Bottle / Tile PASS with 0 regions remains Detected Regions (0)
    rec_tile_pass = InspectionRecord(
        id="insp_tile_pass",
        category="tile",
        model_name="unet",
        anomaly_score=0.2980,
        defect_area_px=0,
        defect_area_pct=0.0,
        region_count=0,
        bounding_boxes_json="[]",
        decision="PASS",
        decision_reason="Clean.",
        **base_kwargs,
    )
    html_tile = build_html_report(rec_tile_pass)
    assert "Detected Regions (0)" in html_tile
