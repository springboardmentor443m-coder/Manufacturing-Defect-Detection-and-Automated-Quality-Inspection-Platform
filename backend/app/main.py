
import os
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .services.prediction import predict_defect


# ==========================================
# 1. APPLICATION CONFIGURATION
# ==========================================

app = FastAPI(
    title="VisionInspect AI",
    description="AI-powered Manufacturing Defect Detection System",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================================
# 2. DIRECTORY CONFIGURATION
# ==========================================

BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)

UPLOAD_DIR = os.path.join(
    BASE_DIR, "backend", "uploads"
)

os.makedirs(UPLOAD_DIR, exist_ok=True)


# ==========================================
# 3. HOME ENDPOINT
# ==========================================

@app.get("/")
def home():
    return {
        "message": "Welcome to VisionInspect AI",
        "status": "Backend is running successfully"
    }


# ==========================================
# 4. HEALTH CHECK ENDPOINT
# ==========================================

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "VisionInspect AI"
    }


# ==========================================
# 5. IMAGE PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
async def predict(
    product: str = Form(...),
    file: UploadFile = File(...)
):

    product = product.lower().strip()

    if product not in ["bottle", "cable"]:
        raise HTTPException(
            status_code=400,
            detail="Product must be bottle or cable."
        )

    allowed_extensions = [".jpg", ".jpeg", ".png", ".bmp"]

    extension = os.path.splitext(file.filename or "")[1].lower()

    if extension not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image format."
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image."
        )

    unique_filename = f"{uuid.uuid4().hex}{extension}"

    image_path = os.path.join(
        UPLOAD_DIR, unique_filename
    )

    try:
        with open(image_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = predict_defect(image_path, product)

        return {
            "success": True,
            "result": result
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        print("Prediction error:", error)

        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Check backend logs."
        )

    finally:
        if os.path.exists(image_path):
            os.remove(image_path)

        await file.close()
