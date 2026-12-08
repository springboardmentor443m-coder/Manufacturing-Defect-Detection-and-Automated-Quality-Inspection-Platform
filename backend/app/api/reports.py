from fastapi import APIRouter
router = APIRouter(prefix="/api/reports", tags=["Reports"])

@router.get("/status")
def report_status():
    return {"status": "starter", "message": "PDF/CSV exports will be implemented in the reporting phase."}
