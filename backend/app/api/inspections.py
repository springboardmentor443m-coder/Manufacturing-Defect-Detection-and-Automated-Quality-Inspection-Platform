from datetime import datetime
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.core.security import require_roles
from app.models.user import User
from app.models.inspection import Image, Inspection, Defect
from app.services.quality import calculate_severity, severity_level, recommended_action, decision_from_level

router = APIRouter(prefix="/inspections", tags=["inspections"])


class InspectRequest(BaseModel):
    image_id: int


@router.post("")
def create_inspection(payload: InspectRequest, db: Session = Depends(get_db), current_user: User = Depends(require_roles("admin", "inspector"))):
    image = db.query(Image).filter(Image.id == payload.image_id).first()
    if not image:
        raise HTTPException(status_code=404, detail="Image not found")

    insp = Inspection(image_id=image.id, requested_by=current_user.id, status="running")
    db.add(insp)
    db.flush()

    # Milestone 1 stub pipeline: no defect for dataset 'good' else generate sample finding
    if image.dataset_label == "good":
        insp.status = "completed"
        insp.decision = "pass"
        insp.overall_severity_score = 0.0
        insp.overall_severity_level = "low"
        insp.summary = "No defects detected (stub pipeline)."
    else:
        # Example/stub defect using scoring framework
        size_s, loc_s, type_s, conf_pct = 70.0, 60.0, 65.0, 90.0
        sev = calculate_severity(size_s, loc_s, type_s, conf_pct)
        level = severity_level(sev)
        defect = Defect(
            inspection_id=insp.id, defect_type=image.dataset_label or "surface_anomaly", confidence=0.90,
            bbox_x=10, bbox_y=10, bbox_w=100, bbox_h=80,
            size_score=size_s, location_score=loc_s, defect_type_score=type_s,
            severity_score=sev, severity_level=level, recommended_action=recommended_action(level),
        )
        db.add(defect)
        insp.status = "completed"
        insp.overall_severity_score = sev
        insp.overall_severity_level = level
        insp.decision = decision_from_level(level)
        insp.summary = f"Detected {defect.defect_type} with severity {level} (stub pipeline)."

    insp.completed_at = datetime.utcnow()
    db.commit()
    db.refresh(insp)
    return {"id": insp.id, "status": insp.status, "decision": insp.decision,
            "overall_severity_score": insp.overall_severity_score,
            "overall_severity_level": insp.overall_severity_level, "summary": insp.summary}


@router.get("")
def list_inspections(db: Session = Depends(get_db), _: User = Depends(require_roles("admin", "inspector", "viewer"))):
    items = db.query(Inspection).order_by(Inspection.created_at.desc()).limit(100).all()
    return [{"id": i.id, "image_id": i.image_id, "status": i.status, "decision": i.decision,
             "overall_severity_score": i.overall_severity_score, "overall_severity_level": i.overall_severity_level,
             "created_at": i.created_at} for i in items]
