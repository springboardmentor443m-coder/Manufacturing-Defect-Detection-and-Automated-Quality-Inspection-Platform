"""Defect prediction engine: runs the category's model on stored images and saves the results."""

from __future__ import annotations

import logging
import threading
import uuid

import cv2
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import get_settings
from app.db import SessionLocal
from app.ml import service as ml
from app.ml.service import MODEL_VERSION
from app.models import Batch, BatchStatus, DefectPrediction, InspectionImage, InspectionStatus, ValidationStatus
from app.services import quality

log = logging.getLogger(__name__)
_running: set[int] = set()  # batch ids currently being inspected
_running_lock = threading.Lock()


def inspect_image(db: Session, image: InspectionImage) -> DefectPrediction | None:
    """Predict one image. Returns None when no model exists for its category."""
    if image.validation_status == ValidationStatus.rejected:
        image.inspection_status = InspectionStatus.skipped
        return None
    model = ml.load_model(image.product_category)
    if model is None:
        return None

    from app.ml.patchcore import heatmap_rgba

    storage = get_settings().storage_dir
    img = cv2.imread(str(storage / image.stored_path), cv2.IMREAD_COLOR)
    if img is None:
        image.inspection_status = InspectionStatus.skipped
        return None

    pred = model.predict(img)
    heat_rel = f"heatmaps/{image.batch_id}/{uuid.uuid4().hex}.png"
    (storage / heat_rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(storage / heat_rel), heatmap_rgba(pred.anomaly_map, model.pixel_threshold))

    old = image.prediction
    if old is not None and old.heatmap_path:
        (storage / old.heatmap_path).unlink(missing_ok=True)
    values = dict(
        model_version=MODEL_VERSION,
        anomaly_score=round(pred.score, 5),
        normalized_score=round(pred.normalized, 2),
        threshold=round(model.image_threshold, 5),
        is_defective=bool(pred.is_defective),
        regions=pred.regions,
        heatmap_path=heat_rel,
        inference_ms=pred.inference_ms,
    )
    if old is None:
        image.prediction = DefectPrediction(**values)
    else:
        for k, v in values.items():
            setattr(old, k, v)
    # Milestone 3: defect type, severity score and quality-control decision
    quality.save_assessment(image, quality.assess(image.product_category, model, img, pred))
    image.inspection_status = InspectionStatus.inspected
    return image.prediction


def inspect_batch(batch_id: int, only_pending: bool = True) -> dict:
    """Run detection on a batch (in its own DB session). Safe to call from a background thread."""
    with _running_lock:
        if batch_id in _running:
            return {"started": False, "reason": "already running"}
        _running.add(batch_id)
    summary = {"inspected": 0, "defective": 0, "no_model": 0, "skipped": 0}
    try:
        with SessionLocal() as db:
            batch = db.scalar(select(Batch).where(Batch.id == batch_id)
                              .options(selectinload(Batch.images).selectinload(InspectionImage.prediction),
                                       selectinload(Batch.images).selectinload(InspectionImage.assessment)))
            if batch is None:
                return {"started": False, "reason": "batch not found"}
            batch.status = BatchStatus.processing
            db.commit()
            for image in sorted(batch.images, key=lambda i: i.id):
                if only_pending and image.inspection_status != InspectionStatus.pending:
                    continue
                try:
                    pred = inspect_image(db, image)
                except Exception:  # keep going; one bad image must not stop the batch
                    log.exception("inspection failed for image %s", image.id)
                    pred = None
                if pred is not None:
                    summary["inspected"] += 1
                    summary["defective"] += int(pred.is_defective)
                elif image.inspection_status == InspectionStatus.skipped:
                    summary["skipped"] += 1
                else:
                    summary["no_model"] += 1
                db.commit()  # commit per image so the UI can show live progress
            batch.status = BatchStatus.completed if summary["no_model"] == 0 else BatchStatus.open
            db.commit()
    finally:
        with _running_lock:
            _running.discard(batch_id)
    return {"started": True, **summary}


def start_batch_inspection(batch_id: int, only_pending: bool = True) -> bool:
    with _running_lock:
        if batch_id in _running:
            return False
    threading.Thread(target=inspect_batch, args=(batch_id, only_pending), daemon=True,
                     name=f"inspect-{batch_id}").start()
    return True


def is_running(batch_id: int) -> bool:
    with _running_lock:
        return batch_id in _running
