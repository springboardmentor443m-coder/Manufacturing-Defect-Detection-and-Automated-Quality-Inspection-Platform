
import json
import shutil
import sqlite3
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

import cv2
import numpy as np

from fastapi import FastAPI, UploadFile, File, HTTPException, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from backend.services.inference import (
    inspect_image as inspect_unet
)

from backend.services.patchcore_inference import (
    inspect_image as inspect_patchcore
)


# --------------------------------------------------
# 1. PROJECT DIRECTORIES
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[1]

UPLOAD_DIR = ROOT_DIR / "datasets" / "uploads"
RESULTS_DIR = ROOT_DIR / "outputs" / "inspections"
DB_PATH = ROOT_DIR / "outputs" / "inspections.db"

for directory in [UPLOAD_DIR, RESULTS_DIR, DB_PATH.parent]:
    directory.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="VisionInspect AI",
    description="AI-powered Manufacturing Defect Detection System",
    version="3.0.0"
)

app.mount(
    "/artifacts",
    StaticFiles(directory=str(RESULTS_DIR)),
    name="artifacts"
)


# --------------------------------------------------
# 3. DATABASE SETUP
# --------------------------------------------------

def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():

    with get_connection() as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS inspections (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                category TEXT NOT NULL,
                model TEXT NOT NULL,
                decision TEXT NOT NULL,
                defect_area_percentage REAL NOT NULL,
                defect_regions INTEGER NOT NULL,
                model_epoch INTEGER,
                threshold REAL,
                created_at TEXT NOT NULL,
                result_json TEXT NOT NULL
            )
        """)


initialize_database()


# --------------------------------------------------
# 4. BASIC API ROUTES
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "VisionInspect AI API is running",
        "status": "success",
        "version": "3.0.0"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }


# --------------------------------------------------
# 5. CREATE INSPECTION
# --------------------------------------------------

@app.post("/inspections")
async def create_inspection(
    file: UploadFile = File(...),
    model: str = Form("Bottle U-Net")
):

    allowed_types = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
        "image/webp": ".webp"
    }

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Only JPG, PNG and WEBP images are allowed."
        )

    if model not in ["Bottle U-Net", "Bottle PatchCore"]:
        raise HTTPException(
            status_code=400,
            detail="Invalid model selected."
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Empty image."
        )

    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=400,
            detail="Maximum file size is 10 MB."
        )

    inspection_id = str(uuid.uuid4())
    extension = allowed_types[file.content_type]

    image_path = UPLOAD_DIR / f"{inspection_id}{extension}"

    image_path.write_bytes(contents)

    try:

        # ------------------------------------------
        # RUN SELECTED AI MODEL
        # ------------------------------------------

        if model == "Bottle U-Net":

            result = inspect_unet(str(image_path))

        else:

            result = inspect_patchcore(str(image_path))


        original = cv2.imread(str(image_path))

        if original is None:
            raise ValueError(
                "Unable to read uploaded image."
            )

        height, width = original.shape[:2]

        # ------------------------------------------
        # GENERATE HEATMAP
        # ------------------------------------------

        probability = result["probability_map"]

        if model == "Bottle PatchCore":

            # Normalize PatchCore anomaly scores
            # for visualization.
            normalized = cv2.normalize(
                probability.astype(np.float32),
                None,
                0,
                255,
                cv2.NORM_MINMAX
            )

            heatmap_values = normalized.astype(np.uint8)

        else:

            # U-Net produces probabilities between 0 and 1.
            heatmap_values = np.uint8(
                np.clip(probability, 0, 1) * 255
            )

        heatmap_values = cv2.resize(
            heatmap_values,
            (width, height),
            interpolation=cv2.INTER_LINEAR
        )

        heatmap = cv2.applyColorMap(
            heatmap_values,
            cv2.COLORMAP_JET
        )

        # ------------------------------------------
        # GENERATE OVERLAY
        # ------------------------------------------

        overlay = cv2.addWeighted(
            original,
            0.6,
            heatmap,
            0.4,
            0
        )

        # ------------------------------------------
        # SAVE INSPECTION ARTIFACTS
        # ------------------------------------------

        original_path = RESULTS_DIR / (
            f"{inspection_id}_original{extension}"
        )

        shutil.copy2(image_path, original_path)

        mask_path = RESULTS_DIR / f"{inspection_id}_mask.png"
        heatmap_path = RESULTS_DIR / f"{inspection_id}_heatmap.png"
        overlay_path = RESULTS_DIR / f"{inspection_id}_overlay.png"

        cv2.imwrite(
            str(mask_path),
            (result["mask"] * 255).astype(np.uint8)
        )

        cv2.imwrite(
            str(heatmap_path),
            heatmap
        )

        cv2.imwrite(
            str(overlay_path),
            overlay
        )

        # ------------------------------------------
        # INSPECTION DECISION
        # ------------------------------------------

        # Conservative rule:
        # Any detected region requires manual review.

        decision = (
            "REVIEW"
            if result["regions"]
            else "PASS"
        )

        created_at = datetime.now(
            timezone.utc
        ).isoformat()

        # ------------------------------------------
        # GENERATE INSPECTION REPORT
        # ------------------------------------------

        report = {
            "inspection_id": inspection_id,
            "filename": file.filename,
            "category": "Bottle",
            "model": result["model"],
            "model_epoch": result["model_epoch"],
            "threshold": result["threshold"],
            "defect_area_percentage": result[
                "defect_area_percentage"
            ],
            "defect_regions": result["regions"],
            "decision": decision,
            "created_at": created_at,

            "artifacts": {
                "original": (
                    f"/artifacts/{inspection_id}_original{extension}"
                ),
                "mask": (
                    f"/artifacts/{inspection_id}_mask.png"
                ),
                "heatmap": (
                    f"/artifacts/{inspection_id}_heatmap.png"
                ),
                "overlay": (
                    f"/artifacts/{inspection_id}_overlay.png"
                )
            }
        }

        # ------------------------------------------
        # SAVE INSPECTION HISTORY
        # ------------------------------------------

        with get_connection() as connection:

            connection.execute("""
                INSERT INTO inspections (
                    id,
                    filename,
                    category,
                    model,
                    decision,
                    defect_area_percentage,
                    defect_regions,
                    model_epoch,
                    threshold,
                    created_at,
                    result_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                inspection_id,
                file.filename or "uploaded_image",
                "Bottle",
                result["model"],
                decision,
                result["defect_area_percentage"],
                len(result["regions"]),
                result["model_epoch"],
                result["threshold"],
                created_at,
                json.dumps(report)
            ))

        return report

    except HTTPException:
        image_path.unlink(missing_ok=True)
        raise

    except Exception as error:

        image_path.unlink(missing_ok=True)

        raise HTTPException(
            status_code=500,
            detail=f"Inspection failed: {str(error)}"
        )


# --------------------------------------------------
# 6. RETRIEVE INSPECTION HISTORY
# --------------------------------------------------

@app.get("/inspections")
def get_inspections(limit: int = 50):

    limit = max(1, min(limit, 200))

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                id,
                filename,
                category,
                model,
                decision,
                defect_area_percentage,
                defect_regions,
                created_at
            FROM inspections
            ORDER BY created_at DESC
            LIMIT ?
        """, (limit,)).fetchall()

    return {
        "total_returned": len(rows),
        "inspections": [dict(row) for row in rows]
    }


# --------------------------------------------------
# 7. RETRIEVE INSPECTION REPORT
# --------------------------------------------------

@app.get("/inspections/{inspection_id}")
def get_inspection(inspection_id: str):

    with get_connection() as connection:

        row = connection.execute(
            "SELECT result_json FROM inspections WHERE id = ?",
            (inspection_id,)
        ).fetchone()

    if row is None:
        raise HTTPException(
            status_code=404,
            detail="Inspection not found."
        )

    return json.loads(row["result_json"])


# --------------------------------------------------
# 8. RETRIEVE INSPECTION OVERLAY
# --------------------------------------------------

@app.get("/inspections/{inspection_id}/overlay")
def get_overlay(inspection_id: str):

    path = RESULTS_DIR / f"{inspection_id}_overlay.png"

    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="Overlay not found."
        )

    return FileResponse(
        path,
        media_type="image/png"
    )


# --------------------------------------------------
# 9. ANALYTICS OVERVIEW
# --------------------------------------------------

@app.get("/analytics/overview")
def analytics_overview():

    with get_connection() as connection:

        total = connection.execute(
            "SELECT COUNT(*) FROM inspections"
        ).fetchone()[0]

        decisions = connection.execute("""
            SELECT decision, COUNT(*) AS count
            FROM inspections
            GROUP BY decision
        """).fetchall()

        average_area = connection.execute(
            "SELECT AVG(defect_area_percentage) FROM inspections"
        ).fetchone()[0]

    return {
        "total_inspections": total,

        "decisions": {
            row["decision"]: row["count"]
            for row in decisions
        },

        "average_defect_area_percentage": round(
            average_area or 0,
            4
        )
    }


# --------------------------------------------------
# 10. ANALYTICS TRENDS
# --------------------------------------------------

@app.get("/analytics/trends")
def analytics_trends(days: int = 7):

    days = max(1, min(days, 30))

    today = datetime.now(timezone.utc).date()
    start_date = today - timedelta(days=days - 1)

    with get_connection() as connection:

        rows = connection.execute("""
            SELECT
                substr(created_at, 1, 10) AS inspection_date,
                COUNT(*) AS total,

                SUM(
                    CASE WHEN decision = 'PASS'
                    THEN 1 ELSE 0 END
                ) AS passed,

                SUM(
                    CASE WHEN decision = 'REVIEW'
                    THEN 1 ELSE 0 END
                ) AS review,

                AVG(defect_area_percentage) AS average_defect_area

            FROM inspections

            WHERE substr(created_at, 1, 10) >= ?
              AND substr(created_at, 1, 10) <= ?

            GROUP BY substr(created_at, 1, 10)
            ORDER BY inspection_date

        """, (
            start_date.isoformat(),
            today.isoformat()
        )).fetchall()

    daily_data = {
        row["inspection_date"]: row
        for row in rows
    }

    trends = []

    for offset in range(days):

        current_date = start_date + timedelta(days=offset)
        date_key = current_date.isoformat()

        row = daily_data.get(date_key)

        trends.append({
            "date": date_key,
            "total_inspections": row["total"] if row else 0,
            "passed": row["passed"] if row else 0,
            "review": row["review"] if row else 0,

            "average_defect_area_percentage": round(
                row["average_defect_area"] or 0,
                4
            ) if row else 0
        })

    return {
        "period_days": days,
        "trends": trends
    }


# --------------------------------------------------
# 11. AVAILABLE AI MODELS
# --------------------------------------------------

@app.get("/models")
def get_models():

    return {
        "models": [
            {
                "name": "Bottle U-Net",
                "category": "Bottle",
                "type": "Segmentation",
                "status": "available",
                "default": True
            },
            {
                "name": "Bottle PatchCore",
                "category": "Bottle",
                "type": "Anomaly Detection",
                "status": "available",
                "default": False
            }
        ]
    }
