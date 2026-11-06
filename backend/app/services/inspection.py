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


CHUNK = 8  # images per backbone forward pass


def _load(image: InspectionImage):
    """Returns (model, BGR image) or None when the image cannot be inspected (status updated)."""
    if image.validation_status == ValidationStatus.rejected:
        image.inspection_status = InspectionStatus.skipped
        return None
    model = ml.load_model(image.product_category)
    if model is None:
        return None
    img = cv2.imread(str(get_settings().storage_dir / image.stored_path), cv2.IMREAD_COLOR)
    if img is None:
        image.inspection_status = InspectionStatus.skipped
        return None
    return model, img


def _apply(image: InspectionImage, model, img, pred) -> DefectPrediction:
    """Persist one prediction: heatmap PNG, DefectPrediction row and quality assessment."""
    from app.ml.patchcore import heatmap_rgba

    storage = get_settings().storage_dir
    heat_rel = f"heatmaps/{image.batch_id}/{uuid.uuid4().hex}.png"
    (storage / heat_rel).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(storage / heat_rel), heatmap_rgba(pred.anomaly_map, model.pixel_threshold),
                [cv2.IMWRITE_PNG_COMPRESSION, 1])  # ~3× faster encode, heatmaps are small anyway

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


def inspect_image(db: Session, image: InspectionImage) -> DefectPrediction | None:
    """Predict one image. Returns None when no model exists for its category."""
    loaded = _load(image)
    if loaded is None:
        return None
    model, img = loaded
    return _apply(image, model, img, model.predict(img))


def inspect_batch(batch_id: int, only_pending: bool = True) -> dict:
    """Run the full pipeline on a batch (own DB session; safe in a background thread).

    Milestone 4: images are processed in chunks of CHUNK per backbone forward pass, and the
    classifier reuses the detection features, so each image goes through the CNN once.
    """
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
            todo = [i for i in sorted(batch.images, key=lambda i: i.id)
                    if not (only_pending and i.inspection_status != InspectionStatus.pending)]
            for start in range(0, len(todo), CHUNK):
                ready = []
                for image in todo[start : start + CHUNK]:
                    loaded = _load(image)
                    if loaded is not None:
                        ready.append((image, *loaded))
                    elif image.inspection_status == InspectionStatus.skipped:
                        summary["skipped"] += 1
                    else:
                        summary["no_model"] += 1
                if ready:
                    model = ready[0][1]
                    try:
                        preds = model.predict_many([img for _, _, img in ready])
                    except Exception:
                        log.exception("batched inference failed for batch %s; falling back to single images", batch_id)
                        preds = [None] * len(ready)
                    for (image, mdl, img), pred in zip(ready, preds):
                        try:
                            saved = _apply(image, mdl, img, pred if pred is not None else mdl.predict(img))
                            summary["inspected"] += 1
                            summary["defective"] += int(saved.is_defective)
                        except Exception:  # one bad image must not stop the batch
                            log.exception("inspection failed for image %s", image.id)
                            summary["no_model"] += 1
                db.commit()  # commit per chunk so the UI shows live progress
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
