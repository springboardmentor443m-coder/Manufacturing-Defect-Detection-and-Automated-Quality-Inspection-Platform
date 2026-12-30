
import io
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.ensemble import IndustrialEnsemble

app = FastAPI(
    title="Industrial Defect Inspection API",
    description="Five-model automatic industrial defect inspection",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

ensemble = IndustrialEnsemble(PROJECT_ROOT)

@app.get("/")
def home():
    return {
        "message": "Industrial Defect Inspection API is running",
        "models": 5,
        "categories": ["cable", "capsule", "hazelnut"]
    }


@app.post("/inspect")
async def inspect_image(
    category: str,
    file: UploadFile = File(...)
):
    category = category.lower()

    if category not in ["cable", "capsule", "hazelnut"]:
        raise HTTPException(
            status_code=400,
            detail="Category must be cable, capsule, or hazelnut"
        )

    try:
        contents = await file.read()
        image = Image.open(io.BytesIO(contents)).convert("RGB")

        result = ensemble.inspect(image, category)

        heatmap_rgb = cv2.cvtColor(
            result["heatmap"],
            cv2.COLOR_BGR2RGB
        )

        heatmap_image = Image.fromarray(heatmap_rgb)
        buffer = io.BytesIO()
        heatmap_image.save(buffer, format="PNG")

        import base64
        heatmap_base64 = base64.b64encode(
            buffer.getvalue()
        ).decode("utf-8")

        return {
            "category": result["category"],
            "decision": result["decision"],
            "anomaly_score": result["score"],
            "threshold": result["threshold"],
            "score_label": "Anomaly score (not probability)",
            "heatmap": heatmap_base64,
            "models_used": 5
        }

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
