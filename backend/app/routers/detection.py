"""Defect Detection module API: models, training, batch inspection, heatmaps, monitoring stats."""

from datetime import datetime, timedelta, timezone

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import get_settings
from app.core.deps import can_inspect, can_view
from app.db import get_db
from app.ml import service as ml
from app.models import DefectPrediction, InspectionImage, User
from app.services import inspection, mvtec

router = APIRouter(tags=["detection"])


# ---------- models ----------

def _model_summary(category: str) -> dict:
    m = ml.read_metrics(category)
    keys = ("image_auroc", "pixel_auroc", "average_precision", "f1", "precision", "recall", "accuracy",
            "ms_per_image", "trained_at", "memory_bank", "n_train", "model_version")
    cm = ml.read_classifier_metrics(category)
    return {
        "category": category,
        "trained": ml.has_model(category),
        "classifier": {k: cm[k] for k in ("accuracy", "macro_f1", "classes", "n_samples")} if cm else None,
        "training": ml.training_status.get(category),
        **({k: m.get(k) for k in keys} if m else {}),
    }


@router.get("/models")
def list_models(_: User = Depends(can_view)):
    return {"busy": ml.is_training(), "models": [_model_summary(c) for c in mvtec.list_categories()]}


@router.get("/models/{category}")
def model_detail(category: str, _: User = Depends(can_view)):
    if category not in mvtec.list_categories():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown category")
    return {**_model_summary(category), "metrics": ml.read_metrics(category)}


@router.post("/models/{category}/train", status_code=status.HTTP_202_ACCEPTED)
def train_model(category: str, _: User = Depends(can_inspect)):
    if category not in mvtec.list_categories():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown category")
    if not ml.start_training(category):
        raise HTTPException(status.HTTP_409_CONFLICT, "Another model is training; wait for it to finish")
    return {"started": True, "category": category}


# ---------- inspection ----------

@router.post("/batches/{batch_id}/inspect", status_code=status.HTTP_202_ACCEPTED)
def inspect_batch(batch_id: int, rerun: bool = False, db: Session = Depends(get_db), _: User = Depends(can_inspect)):
    from app.models import Batch

    batch = db.get(Batch, batch_id)
    if batch is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Batch not found")
    if not ml.has_model(batch.product_category):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"No trained model for '{batch.product_category}'. Train one on the Models page first.")
    if not inspection.start_batch_inspection(batch_id, only_pending=not rerun):
        raise HTTPException(status.HTTP_409_CONFLICT, "Inspection already running for this batch")
    return {"started": True}


@router.get("/images/{image_id}/heatmap")
def image_heatmap(image_id: int, db: Session = Depends(get_db), _: User = Depends(can_view)):
    pred = db.scalar(select(DefectPrediction).where(DefectPrediction.image_id == image_id))
    if pred is None or not pred.heatmap_path:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image has not been inspected")
    path = get_settings().storage_dir / pred.heatmap_path
    if not path.exists():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Heatmap missing from storage")
    return FileResponse(path, media_type="image/png")


# ---------- monitoring ----------

@router.get("/dashboard/detection")
def detection_stats(category: str | None = None, db: Session = Depends(get_db), _: User = Depends(can_view)):
    q = select(InspectionImage).join(DefectPrediction).options(selectinload(InspectionImage.prediction))
    if category:
        q = q.where(InspectionImage.product_category == category)
    images = db.scalars(q).all()
    if not images:
        return {"inspected": 0}

    preds = [i.prediction for i in images]
    defective = [i for i in images if i.prediction.is_defective]
    latency = np.array([p.inference_ms for p in preds])

    # Agreement with ground truth where it is known (dataset + camera images)
    labelled = [i for i in images if i.ground_truth_label]
    gt = None
    if labelled:
        y = np.array([i.ground_truth_label != "good" for i in labelled])
        p = np.array([i.prediction.is_defective for i in labelled])
        tp, fp = int((y & p).sum()), int((~y & p).sum())
        tn, fn = int((~y & ~p).sum()), int((y & ~p).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        gt = {"n": len(labelled), "tp": tp, "fp": fp, "tn": tn, "fn": fn, "accuracy": round((tp + tn) / len(labelled), 4),
              "precision": round(prec, 4), "recall": round(rec, 4),
              "f1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}

    per_cat: dict[str, dict] = {}
    for i in images:
        c = per_cat.setdefault(i.product_category, {"category": i.product_category, "inspected": 0, "defective": 0})
        c["inspected"] += 1
        c["defective"] += int(i.prediction.is_defective)
    for c in per_cat.values():
        c["defect_rate"] = round(c["defective"] / c["inspected"], 4)

    since = datetime.now(timezone.utc) - timedelta(days=13)
    days = {(since + timedelta(days=k)).date().isoformat(): {"inspected": 0, "defective": 0} for k in range(14)}
    for pr in preds:
        key = pr.created_at.date().isoformat()
        if key in days:
            days[key]["inspected"] += 1
            days[key]["defective"] += int(pr.is_defective)

    hist, edges = np.histogram([p.normalized_score for p in preds], bins=20, range=(0, 100))
    recent = sorted(defective, key=lambda i: i.prediction.created_at, reverse=True)[:12]

    return {
        "inspected": len(images),
        "defective": len(defective),
        "defect_rate": round(len(defective) / len(images), 4),
        "pass_rate": round(1 - len(defective) / len(images), 4),
        "latency_ms": {"mean": round(float(latency.mean()), 1), "p95": round(float(np.percentile(latency, 95)), 1)},
        "regions_found": sum(len(p.regions) for p in preds),
        "ground_truth": gt,
        "per_category": sorted(per_cat.values(), key=lambda c: -c["defect_rate"]),
        "per_day": [{"date": d, **v} for d, v in days.items()],
        "score_histogram": [{"x0": int(edges[k]), "x1": int(edges[k + 1]), "count": int(c)} for k, c in enumerate(hist)],
        "recent_defects": [{"image_id": i.id, "batch_id": i.batch_id, "filename": i.original_filename,
                            "category": i.product_category, "score": i.prediction.normalized_score,
                            "regions": len(i.prediction.regions), "ground_truth": i.ground_truth_label,
                            "at": i.prediction.created_at.isoformat()} for i in recent],
    }
