"""Milestone 3 API: classification/severity results, review workflow, inspection & production reports, analytics."""

import csv
import io
from collections import Counter
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import Response
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.deps import can_view
from app.db import get_db
from app.ml import service as ml
from app.models import Batch, InspectionImage, QualityAssessment, User
from app.routers.batches import BATCH_LOAD, batch_out
from app.schemas import AssessmentOut, ImageOut
from app.services import analytics, quality, severity

router = APIRouter(tags=["quality"])


class ReviewIn(BaseModel):
    decision: str = Field(pattern="^(pass|accept|rework|reject)$")
    note: str | None = Field(default=None, max_length=500)


@router.get("/quality/config")
def config(_: User = Depends(can_view)):
    """The rules in force — shown in the UI so every decision is explainable."""
    return {"weights": severity.WEIGHTS, "levels": severity.LEVELS, "review_confidence": severity.REVIEW_CONFIDENCE,
            "level_actions": severity.LEVEL_ACTIONS, "type_severity": severity.TYPE_SEVERITY,
            "location_profiles": severity.LOCATION_PROFILE, "decision_actions": quality.DECISION_ACTION,
            "lot_aql": quality.LOT_AQL}


@router.get("/quality/review-queue")
def review_queue(state: str = "pending", category: str | None = None, db: Session = Depends(get_db), _: User = Depends(can_view)):
    q = (select(InspectionImage).join(QualityAssessment)
         .options(selectinload(InspectionImage.assessment), selectinload(InspectionImage.prediction)))
    q = q.where(QualityAssessment.review_status == ("pending" if state == "pending" else "resolved"))
    if category:
        q = q.where(InspectionImage.product_category == category)
    imgs = db.scalars(q.order_by(QualityAssessment.severity_score.desc()).limit(200)).all()
    return [{**ImageOut.model_validate(i).model_dump(), "reviewed_by": i.assessment.reviewed_by.full_name if i.assessment.reviewed_by else None}
            for i in imgs]


@router.post("/quality/assessments/{image_id}/review", response_model=AssessmentOut)
def review(image_id: int, body: ReviewIn, db: Session = Depends(get_db), user: User = Depends(can_view)):
    """Quality engineers and supervisors sign off parts held for manual review (or override a decision)."""
    a = db.scalar(select(QualityAssessment).where(QualityAssessment.image_id == image_id))
    if a is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image has no quality assessment")
    quality.resolve_review(a, body.decision, user, body.note)
    db.commit()
    return a


@router.get("/batches/{batch_id}/report")
def inspection_report(batch_id: int, db: Session = Depends(get_db), user: User = Depends(can_view)):
    """Printable inspection report for one batch (lot)."""
    batch = db.scalar(select(Batch).where(Batch.id == batch_id).options(*BATCH_LOAD))
    if batch is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Batch not found")
    imgs = sorted(batch.images, key=lambda i: i.id)
    A = [i.assessment for i in imgs if i.assessment]
    defective = [i for i in imgs if i.assessment and i.assessment.severity_level != "none"]
    types = Counter(i.assessment.defect_type or "unclassified" for i in defective)
    labelled = [i for i in imgs if i.assessment and i.ground_truth_label]
    gt = None
    if labelled:
        det_ok = sum((i.ground_truth_label != "good") == (i.assessment.severity_level != "none") for i in labelled)
        typed = [i for i in labelled if i.ground_truth_label != "good" and i.assessment.defect_type]
        gt = {"n": len(labelled), "detection_agreement": round(det_ok / len(labelled), 4),
              "type_n": len(typed), "type_agreement": round(sum(i.assessment.defect_type == i.ground_truth_label for i in typed) / len(typed), 4) if typed else None}
    recs = []
    disp = quality.lot_disposition(A)
    if disp["status"] == "rejected":
        recs.append("Quarantine the lot and open a non-conformance report (NCR). Run root-cause analysis on the most frequent defect.")
    if disp.get("pending"):
        recs.append(f"Resolve the {disp['pending']} part(s) waiting in the review queue before releasing the lot.")
    if types:
        t, n = types.most_common(1)[0]
        recs.append(f"The most frequent defect is '{t}' ({n} parts). Check the process step that causes it.")
    if disp["status"] == "released":
        recs.append("Lot meets the acceptance criteria. Release to the next stage.")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "generated_by": user.full_name,
        "batch": batch_out(batch).model_dump(),
        "disposition": disp,
        "decisions": {d: sum(1 for a in A if (a.final_decision or a.decision) == d) for d in quality.DECISIONS},
        "severity_levels": {lv: sum(1 for a in A if a.severity_level == lv) for lv in analytics.LEVELS},
        "defect_types": [{"type": t, "count": n} for t, n in types.most_common()],
        "ground_truth_check": gt,
        "recommendations": recs,
        "parts": [{"image_id": i.id, "filename": i.original_filename, "validation": i.validation_status.value,
                   "ground_truth": i.ground_truth_label,
                   "anomaly_score": i.prediction.normalized_score if i.prediction else None,
                   **({k: getattr(i.assessment, k) for k in ("defect_type", "type_probability", "severity_score", "severity_level",
                                                              "decision", "final_decision", "review_status", "action")} if i.assessment else {})}
                  for i in imgs],
    }


@router.get("/analytics/defects")
def defects(category: str | None = None, days: int = 30, db: Session = Depends(get_db), _: User = Depends(can_view)):
    return analytics.defect_analytics(db, category, days)


@router.get("/analytics/spc")
def spc(category: str | None = None, last: int = 30, db: Session = Depends(get_db), _: User = Depends(can_view)):
    return analytics.spc(db, category, last)


@router.get("/reports/production")
def production(days: int = 30, category: str | None = None, db: Session = Depends(get_db), _: User = Depends(can_view)):
    return analytics.production_report(db, days, category)


@router.get("/reports/production.csv")
def production_csv(days: int = 30, category: str | None = None, db: Session = Depends(get_db), _: User = Depends(can_view)):
    r = analytics.production_report(db, days, category)
    buf = io.StringIO()
    w = csv.writer(buf)
    cols = ["category", "batches", "inspected", "yield", "fail_rate", "failed", "pending_review", "critical", "high",
            "top_defect", "top_defect_count", "mean_severity"]
    w.writerow(cols)
    for row in r["categories"]:
        w.writerow([row[c] for c in cols])
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="production_report_{days}d.csv"'})


@router.get("/models/{category}/classifier")
def classifier_metrics(category: str, _: User = Depends(can_view)):
    m = ml.read_classifier_metrics(category)
    if m is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No classifier trained for this category")
    return m
