from pathlib import Path
from uuid import uuid4
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from sqlalchemy.orm import Session
from app.core.config import UPLOAD_DIR, MAX_UPLOAD_MB
from app.core.database import get_db
from app.models import Inspection
from app.services.inspection_service import run_inspection

router = APIRouter(prefix="/api/inspections", tags=["Inspections"])
ALLOWED = {".jpg", ".jpeg", ".png"}

def _serialize_inspection(i: Inspection) -> dict:
    return {
        "id": i.id,
        "inspection_code": i.inspection_code,
        "category": i.category,
        "image_path": i.image_path,
        "status": i.status,
        "decision": i.decision,
        "anomaly_score": i.anomaly_score,
        "severity_score": i.severity_score,
        "notes": i.notes,
        "created_at": i.created_at.isoformat() if i.created_at else None,
    }

@router.post("/upload")
async def upload_for_inspection(category: str = Form(...), file: UploadFile = File(...), db: Session = Depends(get_db)):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED:
        raise HTTPException(400, "Only JPG, JPEG and PNG files are accepted")
    content = await file.read()
    if len(content) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"File exceeds {MAX_UPLOAD_MB} MB")
    saved = UPLOAD_DIR / f"{uuid4().hex}{suffix}"
    saved.write_bytes(content)
    result = run_inspection(str(saved), category)
    inspection = Inspection(
        inspection_code=f"INSP-{uuid4().hex[:8].upper()}",
        category=category,
        image_path=saved.name,
        status=result.get("status", "completed"),
        decision=result.get("decision", "pending"),
        anomaly_score=result.get("anomaly_score"),
        notes=result.get("message"),
    )
    db.add(inspection)
    db.commit()
    db.refresh(inspection)
    return {
        "id": inspection.id,
        "inspection_code": inspection.inspection_code,
        "created_at": inspection.created_at.isoformat() if inspection.created_at else None,
        "filename": saved.name,
        "original_filename": file.filename,
        **result,
    }

@router.get("")
def list_inspections(db: Session = Depends(get_db)):
    rows = db.query(Inspection).order_by(Inspection.id.desc()).all()
    return [_serialize_inspection(i) for i in rows]
