from fastapi import APIRouter
from app.services.severity_service import calculate_severity
router = APIRouter(prefix="/api/defects", tags=["Defects"])

@router.post("/severity")
def severity(payload: dict):
    required = ["size", "location", "defect_type", "confidence"]
    if any(k not in payload for k in required):
        return {"error": f"Required fields: {', '.join(required)}"}
    return calculate_severity(*(float(payload[k]) for k in required))
