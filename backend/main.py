
from pathlib import Path
import shutil
import uuid

from fastapi import FastAPI, UploadFile, File, HTTPException
from src.inference.pipeline import InspectionPipeline

app = FastAPI(
    title="VisionInspect AI API",
    description="AI-based manufacturing defect inspection",
    version="1.0"
)

pipeline = None

@app.on_event("startup")
def load_models():
    global pipeline

    try:
        pipeline = InspectionPipeline()
        print("VisionInspect AI models loaded successfully.")
    except Exception as e:
        print(f"Model loading failed: {e}")
        raise


@app.get("/")
def home():
    return {
        "message": "Welcome to VisionInspect AI API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "ok",
        "models_loaded": pipeline is not None
    }


@app.post("/inspect")
async def inspect_product(file: UploadFile = File(...)):

    if pipeline is None:
        raise HTTPException(
            status_code=503,
            detail="Models are not loaded."
        )

    allowed_extensions = {".png", ".jpg", ".jpeg"}

    suffix = Path(file.filename or "").suffix.lower()

    if suffix not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail="Only PNG, JPG and JPEG images are supported."
        )

    upload_dir = Path("artifacts/uploads")
    upload_dir.mkdir(parents=True, exist_ok=True)

    temp_path = upload_dir / f"{uuid.uuid4().hex}{suffix}"

    try:
        with temp_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = pipeline.inspect(temp_path)

        return {
            "filename": file.filename,

            "unet": {
                "defect_area_pixels":
                    result["unet"]["defect_area_pixels"],
                "defect_area_ratio":
                    result["unet"]["defect_area_ratio"],
                "threshold":
                    result["unet"]["threshold"]
            },

            "patchcore": {
                "anomaly_score":
                    result["patchcore"]["anomaly_score"],
                "defect_area_pixels":
                    result["patchcore"]["defect_area_pixels"],
                "defect_area_ratio":
                    result["patchcore"]["defect_area_ratio"],
                "threshold":
                    result["patchcore"]["threshold"]
            }
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )

    finally:
        temp_path.unlink(missing_ok=True)
        await file.close()
