"""Inspection upload, inference orchestration, history, and artifact routes."""

from datetime import datetime
import json
from pathlib import Path
import shutil
from typing import Optional
import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, Query, UploadFile, status
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from sqlalchemy import asc, desc
from sqlalchemy.orm import Session

from app.core.config import settings
from app.database.database import get_db
from app.database.models import InspectionRecord
from app.schemas.inspection import BoundingBox, InspectionListResponse, InspectionResponse
from app.services.inference_service import ModelNotLoadedError, predict
from app.utils.image_validation import validate_category_and_model, validate_image_upload

router = APIRouter(prefix="/inspections", tags=["inspections"])

STANDARD_LIMITATIONS = [
    "Academic research prototype trained on MVTec AD (bottle, metal_nut, tile); not a validated safety-critical industrial inspection system.",
    "Model anomaly/probability scores are uncalibrated and do not represent physical defect severity.",
    "Measurements are reported in pixels only; millimeter sizing requires camera calibration.",
]


def record_to_response(record: InspectionRecord) -> InspectionResponse:
    """Convert an ORM InspectionRecord to an API InspectionResponse."""
    try:
        raw_boxes = json.loads(record.bounding_boxes_json or "[]")
    except json.JSONDecodeError:
        raw_boxes = []

    boxes = [BoundingBox(**box) for box in raw_boxes]
    return InspectionResponse(
        id=record.id,
        created_at=record.created_at,
        category=record.category,
        model_name=record.model_name,
        model_version=record.model_version,
        anomaly_score=record.anomaly_score,
        defect_area_px=record.defect_area_px,
        defect_area_pct=record.defect_area_pct,
        region_count=record.region_count,
        bounding_boxes=boxes,
        decision=record.decision,
        decision_reason=record.decision_reason,
        inference_time_ms=record.inference_time_ms,
        image_width=record.image_width,
        image_height=record.image_height,
        original_filename=record.original_filename,
        original_image_url=f"/inspections/{record.id}/original",
        mask_url=f"/inspections/{record.id}/mask",
        heatmap_url=f"/inspections/{record.id}/heatmap",
        overlay_url=f"/inspections/{record.id}/overlay",
        limitations=STANDARD_LIMITATIONS,
    )


@router.post("", response_model=InspectionResponse, status_code=status.HTTP_201_CREATED)
async def create_inspection(
    file: UploadFile = File(...),
    category: str = Form("bottle"),
    model_name: str = Form("patchcore"),
    db: Session = Depends(get_db),
) -> InspectionResponse:
    """Upload a product image, validate it, run model inference, and store results."""
    norm_category, norm_model = validate_category_and_model(category, model_name)
    validated = await validate_image_upload(file)

    inspection_id = f"insp_{uuid.uuid4().hex[:12]}"
    upload_dir = Path(settings.UPLOAD_DIR)
    upload_dir.mkdir(parents=True, exist_ok=True)
    original_path = upload_dir / f"{inspection_id}{validated.extension}"
    original_path.write_bytes(validated.content)

    try:
        inference_result = predict(
            image_path=original_path,
            category=norm_category,
            model_name=norm_model,
        )
    except ModelNotLoadedError as exc:
        original_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except Exception as exc:
        original_path.unlink(missing_ok=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Model inference failed: {exc}",
        ) from exc

    # Post-processing & quality rules (full OpenCV/rules modules added in Milestone 6)
    try:
        from app.services.image_processing import process_defect_outputs
        from app.services.quality_rules import (
            evaluate_quality_decision,
            get_min_component_area_px,
        )
    except ImportError:
        import numpy as np

        binary_mask = np.asarray(inference_result.binary_mask, dtype=np.uint8)
        total_pixels = int(binary_mask.shape[0] * binary_mask.shape[1]) or 1
        defect_area_px = int((binary_mask > 0).sum())
        defect_area_pct = round((defect_area_px / total_pixels) * 100.0, 4)

        results_dir = Path(settings.RESULTS_DIR) / inspection_id
        results_dir.mkdir(parents=True, exist_ok=True)
        mask_path = original_path
        heatmap_path = original_path
        overlay_path = original_path
        bounding_boxes = []
        region_count = 0
        decision = "PASS" if defect_area_px == 0 else "REVIEW"
        decision_reason = (
            "No defective pixels above threshold."
            if defect_area_px == 0
            else "Defective region detected; flagged for review."
        )
    else:
        min_area_px = get_min_component_area_px(norm_category, norm_model)
        processed = process_defect_outputs(
            inspection_id=inspection_id,
            original_image_path=original_path,
            anomaly_map=inference_result.anomaly_map,
            binary_mask=inference_result.binary_mask,
            min_component_area_px=min_area_px,
        )
        qc = evaluate_quality_decision(
            category=norm_category,
            model_name=norm_model,
            anomaly_score=inference_result.image_score,
            threshold=inference_result.threshold_used,
            defect_area_px=processed.defect_area_px,
            defect_area_pct=processed.defect_area_pct,
            region_count=processed.region_count,
        )
        mask_path = processed.mask_path
        heatmap_path = processed.heatmap_path
        overlay_path = processed.overlay_path
        defect_area_px = processed.defect_area_px
        defect_area_pct = processed.defect_area_pct
        bounding_boxes = [box.model_dump() for box in processed.bounding_boxes]
        region_count = processed.region_count
        decision = qc.decision
        decision_reason = qc.reason

    record = InspectionRecord(
        id=inspection_id,
        category=norm_category,
        model_name=inference_result.model_name,
        model_version=inference_result.model_version,
        anomaly_score=round(float(inference_result.image_score), 6),
        defect_area_px=defect_area_px,
        defect_area_pct=defect_area_pct,
        region_count=region_count,
        bounding_boxes_json=json.dumps(bounding_boxes),
        decision=decision,
        decision_reason=decision_reason,
        inference_time_ms=round(float(inference_result.inference_time_ms), 2),
        image_width=validated.width,
        image_height=validated.height,
        original_filename=validated.filename,
        original_image_path=str(original_path),
        mask_path=str(mask_path),
        heatmap_path=str(heatmap_path),
        overlay_path=str(overlay_path),
    )
    db.add(record)
    db.commit()
    db.refresh(record)
    return record_to_response(record)


@router.get("", response_model=InspectionListResponse)
def list_inspections(
    decision: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    model_name: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    date_from: Optional[datetime] = Query(default=None),
    date_to: Optional[datetime] = Query(default=None),
    sort_by: str = Query(default="created_at"),
    sort_order: str = Query(default="desc"),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    db: Session = Depends(get_db),
) -> InspectionListResponse:
    """List inspection history with filtering, sorting, and pagination."""
    query = db.query(InspectionRecord)

    if decision:
        query = query.filter(InspectionRecord.decision == decision.strip().upper())
    if category:
        query = query.filter(InspectionRecord.category == category.strip().lower())
    if model_name:
        query = query.filter(InspectionRecord.model_name == model_name.strip().lower())
    if search:
        term = f"%{search.strip()}%"
        query = query.filter(
            (InspectionRecord.id.ilike(term))
            | (InspectionRecord.original_filename.ilike(term))
            | (InspectionRecord.category.ilike(term))
        )
    if date_from:
        query = query.filter(InspectionRecord.created_at >= date_from)
    if date_to:
        query = query.filter(InspectionRecord.created_at <= date_to)

    sort_column_map = {
        "created_at": InspectionRecord.created_at,
        "anomaly_score": InspectionRecord.anomaly_score,
        "defect_area_px": InspectionRecord.defect_area_px,
        "defect_area_pct": InspectionRecord.defect_area_pct,
        "decision": InspectionRecord.decision,
        "inference_time_ms": InspectionRecord.inference_time_ms,
    }
    sort_col = sort_column_map.get(sort_by, InspectionRecord.created_at)
    order_fn = asc if sort_order.lower() == "asc" else desc
    query = query.order_by(order_fn(sort_col))

    total = query.count()
    records = query.offset((page - 1) * page_size).limit(page_size).all()
    return InspectionListResponse(
        items=[record_to_response(r) for r in records],
        total=total,
        page=page,
        page_size=page_size,
    )


@router.get("/{inspection_id}", response_model=InspectionResponse)
def get_inspection(
    inspection_id: str,
    db: Session = Depends(get_db),
) -> InspectionResponse:
    """Return full details for a single inspection."""
    record = db.get(InspectionRecord, inspection_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspection '{inspection_id}' not found.",
        )
    return record_to_response(record)


def _serve_artifact(inspection_id: str, attr: str, db: Session) -> FileResponse:
    record = db.get(InspectionRecord, inspection_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspection '{inspection_id}' not found.",
        )
    path = Path(getattr(record, attr))
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Artifact '{attr}' for inspection '{inspection_id}' not found on disk.",
        )
    return FileResponse(path)


@router.get("/{inspection_id}/original")
def get_original_image(inspection_id: str, db: Session = Depends(get_db)) -> FileResponse:
    return _serve_artifact(inspection_id, "original_image_path", db)


@router.get("/{inspection_id}/mask")
def get_mask_image(inspection_id: str, db: Session = Depends(get_db)) -> FileResponse:
    return _serve_artifact(inspection_id, "mask_path", db)


@router.get("/{inspection_id}/heatmap")
def get_heatmap_image(inspection_id: str, db: Session = Depends(get_db)) -> FileResponse:
    return _serve_artifact(inspection_id, "heatmap_path", db)


@router.get("/{inspection_id}/overlay")
def get_overlay_image(inspection_id: str, db: Session = Depends(get_db)) -> FileResponse:
    return _serve_artifact(inspection_id, "overlay_path", db)


@router.get("/{inspection_id}/report")
def get_inspection_report(
    inspection_id: str,
    format: str = Query(default="json"),
    db: Session = Depends(get_db),
):
    """Return or download an inspection report as JSON or standalone HTML."""
    from app.services.report_service import build_html_report, build_json_report

    record = db.get(InspectionRecord, inspection_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspection '{inspection_id}' not found.",
        )

    fmt = format.strip().lower()
    if fmt == "html":
        html = build_html_report(record)
        return HTMLResponse(
            content=html,
            headers={
                "Content-Disposition": f'attachment; filename="{record.id}_report.html"'
            },
        )
    if fmt == "json":
        return JSONResponse(content=build_json_report(record))

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Unsupported report format. Use 'json' or 'html'.",
    )


def _is_path_referenced_by_others(db: Session, inspection_id: str, path_str: str) -> bool:
    """Return True if any other InspectionRecord still references the same file path."""
    if not path_str:
        return False
    other = (
        db.query(InspectionRecord.id)
        .filter(InspectionRecord.id != inspection_id)
        .filter(
            (InspectionRecord.original_image_path == path_str)
            | (InspectionRecord.mask_path == path_str)
            | (InspectionRecord.heatmap_path == path_str)
            | (InspectionRecord.overlay_path == path_str)
        )
        .first()
    )
    return other is not None


@router.delete("/{inspection_id}")
def delete_inspection(
    inspection_id: str,
    db: Session = Depends(get_db),
) -> dict:
    """Delete an inspection record and safely remove only its associated files."""
    record = db.get(InspectionRecord, inspection_id)
    if record is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Inspection '{inspection_id}' not found.",
        )

    candidate_paths = {
        record.original_image_path,
        record.mask_path,
        record.heatmap_path,
        record.overlay_path,
    }
    paths_to_delete = [
        Path(p)
        for p in candidate_paths
        if p and not _is_path_referenced_by_others(db, inspection_id, p)
    ]

    try:
        db.delete(record)
        db.commit()
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to delete inspection record: {exc}",
        ) from exc

    for file_path in paths_to_delete:
        try:
            if file_path.is_file():
                file_path.unlink(missing_ok=True)
        except OSError:
            pass

    results_root = Path(settings.RESULTS_DIR).resolve()
    inspection_results_dir = (results_root / inspection_id).resolve()
    if (
        inspection_results_dir.parent == results_root
        and inspection_results_dir.is_dir()
    ):
        shutil.rmtree(inspection_results_dir, ignore_errors=True)

    return {"status": "deleted", "id": inspection_id}
