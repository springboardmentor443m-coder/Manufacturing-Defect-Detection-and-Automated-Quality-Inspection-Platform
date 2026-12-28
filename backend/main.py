
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, UnidentifiedImageError
from io import BytesIO

from backend.model_loader import (
    PRODUCTS,
    DEVICE,
    unet_model,
    defect_classifier,
    CLASS_NAMES
)

from backend.predictor import predict_anomaly


# ==========================================
# FASTAPI APPLICATION
# ==========================================

app = FastAPI(
    title="VisionInspect AI",
    description=(
        "AI-powered Manufacturing Defect Detection, "
        "Segmentation and Classification Platform"
    ),
    version="3.0.0"
)


# ==========================================
# CORS CONFIGURATION
# ==========================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
        "http://127.0.0.1:5173",
        "http://localhost:5173"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================
# HOME ENDPOINT
# ==========================================

@app.get("/")
def home():

    return {
        "application": "VisionInspect AI",
        "message": "Welcome to VisionInspect AI API",
        "status": "Running",
        "version": "3.0.0"
    }


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "device": str(DEVICE),

        "models_loaded": True,

        "anomaly_detection": "PatchCore",
        "segmentation": "U-Net",
        "defect_classification": "ResNet18",

        "anomaly_detection_available": True,
        "segmentation_available": unet_model is not None,
        "classification_available": defect_classifier is not None,

        "classification_classes": len(CLASS_NAMES),

        "supported_products": PRODUCTS
    }


# ==========================================
# GET SUPPORTED PRODUCTS
# ==========================================

@app.get("/products")
def get_products():

    return {
        "products": PRODUCTS,
        "total_products": len(PRODUCTS)
    }


# ==========================================
# IMAGE PREDICTION ENDPOINT
# ==========================================

@app.post("/predict")
async def predict(
    product: str = Form(...),
    file: UploadFile = File(...)
):

    # Validate product
    if product not in PRODUCTS:

        raise HTTPException(
            status_code=400,
            detail="Unsupported product category"
        )

    # Validate file type
    allowed_types = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ]

    if file.content_type not in allowed_types:

        raise HTTPException(
            status_code=400,
            detail="Please upload a JPG, PNG or WEBP image"
        )

    try:

        # Read uploaded image
        contents = await file.read()

        if not contents:
            raise HTTPException(
                status_code=400,
                detail="Uploaded image is empty"
            )

        image = Image.open(
            BytesIO(contents)
        ).convert("RGB")

        # Run all three models
        result = predict_anomaly(
            image=image,
            product=product
        )

        # Return complete inspection results
        return {
            "success": True,
            "filename": file.filename,
            "product": product,

            # PatchCore output
            "prediction": result["prediction"],
            "anomaly_score": result["anomaly_score"],
            "threshold": result["threshold"],
            "heatmap": result["heatmap"],

            # Defect classification output
            "defect_type": result["defect_type"],
            "classification_confidence": (
                result["classification_confidence"]
            ),

            # U-Net segmentation output
            "segmentation_mask": result["segmentation_mask"],
            "defect_area_percentage": (
                result["defect_area_percentage"]
            ),

            # Model information
            "models": {
                "anomaly_detection": "PatchCore",
                "segmentation": "U-Net",
                "defect_classification": "ResNet18"
            }
        }

    except UnidentifiedImageError:

        raise HTTPException(
            status_code=400,
            detail="Invalid image file"
        )

    except HTTPException:
        raise

    except Exception as e:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )

    finally:
        await file.close()
