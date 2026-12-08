from fastapi import APIRouter
router = APIRouter(prefix="/api/auth", tags=["Authentication"])

@router.post("/login")
def login_placeholder():
    return {"status": "not_configured", "message": "JWT login will be implemented before enabling real user accounts."}
