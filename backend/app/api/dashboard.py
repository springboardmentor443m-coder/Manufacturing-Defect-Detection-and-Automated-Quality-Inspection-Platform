from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import func
from app.core.database import get_db
from app.core.security import require_roles
from app.models.user import User
from app.models.inspection import Inspection, Defect

router = APIRouter(prefix="/dashboard", tags=["dashboard"])


@router.get("/summary")
def summary(db: Session = Depends(get_db), _: User = Depends(require_roles("admin", "inspector", "viewer"))):
    total = db.query(func.count(Inspection.id)).scalar() or 0
    passed = db.query(func.count(Inspection.id)).filter(Inspection.decision == "pass").scalar() or 0
    failed = db.query(func.count(Inspection.id)).filter(Inspection.decision == "fail").scalar() or 0
    review = db.query(func.count(Inspection.id)).filter(Inspection.decision == "review").scalar() or 0
    critical = db.query(func.count(Inspection.id)).filter(Inspection.overall_severity_level == "critical").scalar() or 0
    defect_types = db.query(Defect.defect_type, func.count(Defect.id)).group_by(Defect.defect_type).all()
    pass_rate = round((passed / total) * 100, 2) if total else 0.0
    return {
        "total_inspections": total,
        "pass_rate": pass_rate,
        "passed": passed,
        "failed": failed,
        "review": review,
        "critical_defects": critical,
        "defect_types": [{"type": t, "count": c} for t, c in defect_types],
    }
