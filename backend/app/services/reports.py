"""Image quality analysis reports (Milestone 2)."""

from __future__ import annotations

import csv
import io
from collections import Counter, defaultdict
from datetime import datetime, timezone

import cv2
import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import get_settings
from app.models import Batch, InspectionImage
from app.services.preprocessing import FEATURE_LABELS, extract_features

METRICS = ["sharpness", "brightness", "contrast", "noise_sigma", "entropy", "edge_density", "colorfulness", "dynamic_range"]


def ensure_features(db: Session, images: list[InspectionImage]) -> None:
    """Back-fill features for images ingested before Milestone 2."""
    storage = get_settings().storage_dir
    changed = False
    for img in images:
        if img.features is None and img.width:
            data = cv2.imread(str(storage / img.stored_path), cv2.IMREAD_COLOR)
            if data is not None:
                img.features = extract_features(data)
                changed = True
    if changed:
        db.commit()


def _stats(values: list[float]) -> dict:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {}
    p5, p25, p50, p75, p95 = np.percentile(a, [5, 25, 50, 75, 95])
    return {"mean": round(a.mean(), 4), "std": round(a.std(), 4), "min": round(a.min(), 4), "p5": round(p5, 4),
            "p25": round(p25, 4), "median": round(p50, 4), "p75": round(p75, 4), "p95": round(p95, 4), "max": round(a.max(), 4)}


def _histogram(values: list[float], bins: int = 20) -> list[dict]:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return []
    counts, edges = np.histogram(a, bins=bins)
    return [{"x0": round(float(edges[i]), 4), "x1": round(float(edges[i + 1]), 4), "count": int(c)} for i, c in enumerate(counts)]


def select_images(db: Session, batch_id: int | None, category: str | None) -> list[InspectionImage]:
    q = select(InspectionImage).options(selectinload(InspectionImage.prediction))
    if batch_id is not None:
        q = q.where(InspectionImage.batch_id == batch_id)
    if category:
        q = q.where(InspectionImage.product_category == category.lower())
    return list(db.scalars(q.order_by(InspectionImage.id)).all())


def quality_report(db: Session, batch_id: int | None = None, category: str | None = None) -> dict:
    images = select_images(db, batch_id, category)
    ensure_features(db, images)
    usable = [i for i in images if i.features]

    metric_values = {m: [i.features[m] for i in usable] for m in METRICS}
    stats = {m: _stats(v) for m, v in metric_values.items()}

    # Outliers: robust z-score (median / MAD) above 3.5 on any metric
    outliers = []
    for m, vals in metric_values.items():
        a = np.asarray(vals, dtype=np.float64)
        if a.size < 8:
            continue
        med = np.median(a)
        mad = np.median(np.abs(a - med)) or 1e-9
        z = 0.6745 * (a - med) / mad
        for img, zi, v in zip(usable, z, a):
            if abs(zi) > 3.5:
                outliers.append({"image_id": img.id, "filename": img.original_filename, "batch_id": img.batch_id,
                                 "metric": m, "value": round(float(v), 4), "z": round(float(zi), 2),
                                 "direction": "high" if zi > 0 else "low"})
    outliers.sort(key=lambda o: -abs(o["z"]))

    validation = Counter(i.validation_status.value for i in images)
    issues = Counter(m.split(" (")[0] for i in images for m in i.validation_messages)

    per_category = defaultdict(list)
    for i in usable:
        per_category[i.product_category].append(i)
    categories = []
    for cat, imgs in sorted(per_category.items()):
        f = lambda k: round(float(np.mean([x.features[k] for x in imgs])), 3)  # noqa: E731
        categories.append({"category": cat, "images": len(imgs), "sharpness": f("sharpness"), "brightness": f("brightness"),
                           "contrast": f("contrast"), "noise_sigma": f("noise_sigma"), "entropy": f("entropy")})

    inspected = [i for i in images if i.prediction is not None]
    detection = None
    if inspected:
        defective = [i for i in inspected if i.prediction.is_defective]
        detection = {"inspected": len(inspected), "defective": len(defective),
                     "defect_rate": round(len(defective) / len(inspected), 4),
                     "mean_inference_ms": round(float(np.mean([i.prediction.inference_ms for i in inspected])), 1)}

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "scope": {"batch_id": batch_id, "category": category,
                  "batch_name": db.get(Batch, batch_id).name if batch_id and db.get(Batch, batch_id) else None},
        "total_images": len(images),
        "analysed_images": len(usable),
        "validation": {k: validation.get(k, 0) for k in ("valid", "warning", "rejected")},
        "issues": dict(issues),
        "metrics": {m: {"label": FEATURE_LABELS.get(m, m), "stats": stats[m], "histogram": _histogram(metric_values[m])} for m in METRICS},
        "categories": categories,
        "outliers": outliers[:50],
        "detection": detection,
        "recommendations": recommendations(len(images), validation, stats, outliers),
    }


def recommendations(total: int, validation: Counter, stats: dict, outliers: list) -> list[dict]:
    recs = []
    if total == 0:
        return [{"level": "info", "text": "No images in this scope yet."}]
    rej = validation.get("rejected", 0) / total
    warn = validation.get("warning", 0) / total
    if rej > 0.05:
        recs.append({"level": "critical", "text": f"{rej:.0%} of images were rejected at intake. Check camera connectivity and file export settings."})
    if warn > 0.10:
        recs.append({"level": "warning", "text": f"{warn:.0%} of images have quality warnings (blur or exposure). Check lens focus and lighting."})
    if stats.get("noise_sigma", {}).get("p95", 0) > 6:
        recs.append({"level": "warning", "text": "High sensor noise in the top 5% of images. Enable the bilateral or NL-means denoising step."})
    if stats.get("brightness", {}).get("std", 0) > 35:
        recs.append({"level": "info", "text": "Brightness varies a lot between images. Standardise the lighting, or apply CLAHE enhancement."})
    if len({o["image_id"] for o in outliers}) > max(2, 0.05 * total):
        recs.append({"level": "info", "text": f"{len({o['image_id'] for o in outliers})} images are statistical outliers. Review them before relying on detection results."})
    if not recs:
        recs.append({"level": "ok", "text": "Image quality is consistent and within limits for reliable defect detection."})
    return recs


def quality_csv(db: Session, batch_id: int | None = None, category: str | None = None) -> str:
    images = select_images(db, batch_id, category)
    ensure_features(db, images)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["image_id", "batch_id", "filename", "category", "source", "width", "height", "validation_status",
                "validation_messages", "ground_truth", *METRICS, "predicted_defective", "anomaly_score_0_100", "regions", "inference_ms"])
    for i in images:
        f = i.features or {}
        p = i.prediction
        w.writerow([i.id, i.batch_id, i.original_filename, i.product_category, i.source.value, i.width, i.height,
                    i.validation_status.value, " | ".join(i.validation_messages), i.ground_truth_label or "",
                    *[f.get(m, "") for m in METRICS],
                    "" if p is None else int(p.is_defective), "" if p is None else p.normalized_score,
                    "" if p is None else len(p.regions), "" if p is None else p.inference_ms])
    return buf.getvalue()
