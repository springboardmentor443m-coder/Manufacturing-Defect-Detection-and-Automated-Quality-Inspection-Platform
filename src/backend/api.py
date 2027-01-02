
import io

import numpy as np
from PIL import Image

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.backend.model_loader import VisionAIModelLoader
from src.backend.prediction import VisionAIPredictor
from src.backend.decision_engine import CombinedDecisionEngine


# --------------------------------------------------
# INITIALIZE BACKEND
# --------------------------------------------------

app = FastAPI(
    title="VisionAI - Industrial Defect Inspection API",
    description="Independent AI inference APIs for industrial inspection.",
    version="1.0.0"
)


# --------------------------------------------------
# ENABLE FRONTEND COMMUNICATION (CORS)
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# LOAD MODEL SERVICES
# --------------------------------------------------

model_loader = VisionAIModelLoader()
predictor = VisionAIPredictor(model_loader)
decision_engine = CombinedDecisionEngine(model_loader.root)


# --------------------------------------------------
# COMMON HELPERS
# --------------------------------------------------

def validate_category(category: str):

    category = category.lower().strip()

    if category not in model_loader.categories:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid category. Choose from: {model_loader.categories}"
        )

    return category


async def read_image(file: UploadFile):

    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/bmp"
    ]

    if file.content_type not in allowed_types:
        raise HTTPException(
            status_code=400,
            detail="Upload a JPEG, PNG or BMP image."
        )

    try:
        content = await file.read()

        image = Image.open(
            io.BytesIO(content)
        ).convert("RGB")

        return image

    except Exception:
        raise HTTPException(
            status_code=400,
            detail="Unable to read the uploaded image."
        )


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():

    return {
        "message": "VisionAI Backend is running",
        "available_models": [
            "ResNet18 Classification",
            "SegFormer-B2 Segmentation",
            "PatchCore ResNet18 Anomaly Detection"
        ],
        "categories": model_loader.categories,
        "device": str(model_loader.device)
    }


# --------------------------------------------------
# 1. RESNET18 CLASSIFICATION API
# --------------------------------------------------

@app.post("/predict/classification")
async def classification_api(
    category: str = Form(...),
    file: UploadFile = File(...)
):

    category = validate_category(category)
    image = await read_image(file)

    try:

        result = predictor.predict_classification(
            image,
            category
        )

        return result

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# 2. SEGFORMER-B2 SEGMENTATION API
# --------------------------------------------------

@app.post("/predict/segmentation")
async def segmentation_api(
    category: str = Form(...),
    file: UploadFile = File(...)
):

    category = validate_category(category)
    image = await read_image(file)

    try:

        result = predictor.predict_segmentation(
            image,
            category
        )

        return {
            "model": result["model"],
            "category": result["category"],
            "threshold": result["threshold"],
            "defect_pixel_percentage": result[
                "defect_pixel_percentage"
            ],
            "probability_map": result[
                "probability_map"
            ].tolist(),
            "binary_mask": result[
                "binary_mask"
            ].tolist()
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# 3. PATCHCORE RESNET18 ANOMALY DETECTION API
# --------------------------------------------------

@app.post("/predict/patchcore")
async def patchcore_api(
    category: str = Form(...),
    file: UploadFile = File(...)
):

    category = validate_category(category)
    image = await read_image(file)

    try:

        result = predictor.predict_patchcore(
            image,
            category
        )

        return {
            "model": result["model"],
            "category": result["category"],
            "anomaly_score": result["anomaly_score"],
            "anomaly_map": result[
                "anomaly_map"
            ].tolist()
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )


# --------------------------------------------------
# 4. COMBINED THREE-MODEL INSPECTION API
# --------------------------------------------------

@app.post("/predict/combined")
async def combined_api(
    category: str = Form(...),
    file: UploadFile = File(...)
):

    category = validate_category(category)
    image = await read_image(file)

    try:

        classification_result = predictor.predict_classification(
            image,
            category
        )

        segmentation_result = predictor.predict_segmentation(
            image,
            category
        )

        patchcore_result = predictor.predict_patchcore(
            image,
            category
        )

        report = decision_engine.evaluate(
            category=category,
            classification_result=classification_result,
            segmentation_result=segmentation_result,
            patchcore_result=patchcore_result
        )

        # Attach compact visual maps inside the same combined report
        report["models"]["segformer_b2"]["binary_mask"] = (
            segmentation_result["binary_mask"].tolist()
        )
        report["models"]["patchcore_resnet18"]["anomaly_map"] = (
            np.round(patchcore_result["anomaly_map"], 4).tolist()
        )

        return report

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
