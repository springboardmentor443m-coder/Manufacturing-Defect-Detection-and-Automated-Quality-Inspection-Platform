from fastapi import APIRouter
router = APIRouter(prefix="/api/dashboard", tags=["Dashboard"])

@router.get("/summary")
def summary():
    # Demo values until records and production analytics are populated.
    return {
        "demo": True, "total_inspections": 1284, "passed": 1098,
        "failed": 186, "critical_defects": 24, "pass_rate": 85.5,
        "recent": [
            {"id":"INSP-1024","product":"Metal Nut","category":"metal_nut","result":"Rejected","severity":"Critical","time":"10:42 AM"},
            {"id":"INSP-1023","product":"Bottle","category":"bottle","result":"Passed","severity":"Low","time":"10:35 AM"},
            {"id":"INSP-1022","product":"Cable","category":"cable","result":"Review","severity":"Medium","time":"10:21 AM"}
        ]
    }
