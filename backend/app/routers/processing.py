"""Image Processing module API: pipeline preview and quality reports."""

import base64

import cv2
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.deps import can_view
from app.db import get_db
from app.models import InspectionImage, User
from app.services import reports
from app.services.preprocessing import DENOISE_METHODS, ENHANCE_METHODS, PipelineConfig, config_dict, extract_features, run_pipeline

router = APIRouter(tags=["processing"])


def _jpeg_b64(img, side: int = 512) -> str:
    scale = side / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


@router.get("/processing/options")
def options(_: User = Depends(can_view)):
    return {"denoise": DENOISE_METHODS, "enhance": ENHANCE_METHODS, "defaults": config_dict(PipelineConfig())}


@router.get("/images/{image_id}/pipeline")
def pipeline(image_id: int, resize: int = 512, denoise: str = "bilateral", enhance: str = "clahe",
             sharpen: bool = False, clahe_clip: float = 2.0, gamma: float = 1.2,
             db: Session = Depends(get_db), _: User = Depends(can_view)):
    """Run the preprocessing pipeline on a stored image and return every stage + features before/after."""
    image = db.get(InspectionImage, image_id)
    if image is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image not found")
    img = cv2.imread(str(get_settings().storage_dir / image.stored_path), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Image cannot be decoded")
    try:
        cfg = PipelineConfig(resize, denoise, enhance, sharpen, clahe_clip, gamma).validate()
    except ValueError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e))
    stages = run_pipeline(img, cfg)
    processed = stages[-2][1]  # last stage before the edge map
    return {
        "config": config_dict(cfg),
        "stages": [{"name": n, "image": _jpeg_b64(s), "width": s.shape[1], "height": s.shape[0]} for n, s in stages],
        "features_before": extract_features(img),
        "features_after": extract_features(processed),
    }


@router.get("/reports/quality")
def quality_report(batch_id: int | None = None, category: str | None = None,
                   db: Session = Depends(get_db), _: User = Depends(can_view)):
    return reports.quality_report(db, batch_id, category)


@router.get("/reports/quality.csv")
def quality_report_csv(batch_id: int | None = None, category: str | None = None,
                       db: Session = Depends(get_db), _: User = Depends(can_view)):
    name = f"quality_report_{'batch' + str(batch_id) if batch_id else category or 'all'}.csv"
    return Response(reports.quality_csv(db, batch_id, category), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})
