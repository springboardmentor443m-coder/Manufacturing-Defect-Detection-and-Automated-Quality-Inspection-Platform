
from pathlib import Path
import io

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from ML.autoencoder import ConvAutoencoder
from ML.bottle_data import build_transform, model_checkpoint_path

ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT_PATH = model_checkpoint_path(ROOT)

app = FastAPI(title="VisionInspect-AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=False,
)

model = ConvAutoencoder().to(DEVICE)
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

IMAGE_THRESHOLD = float(checkpoint["image_threshold"])
PIXEL_THRESHOLD = float(checkpoint["pixel_threshold"])
TRANSFORM = build_transform()


@app.get("/")
def home():
    return {
        "message": "VisionInspect-AI API is running",
        "category": "bottle",
        "model": "ConvAutoencoder",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": True,
        "device": str(DEVICE),
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload an image.")

    contents = await file.read()

    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        with Image.open(io.BytesIO(contents)) as image:
            original = image.convert("RGB")
            width, height = original.size
            tensor = TRANSFORM(original).unsqueeze(0).to(DEVICE)
    except (OSError, UnidentifiedImageError):
        raise HTTPException(status_code=400, detail="Invalid image file.")

    with torch.inference_mode():
        reconstruction = model(tensor)

        squared_error = (reconstruction - tensor) ** 2
        image_score = float(squared_error.mean())

        pixel_error = squared_error.mean(dim=1, keepdim=True)

        heatmap = F.interpolate(
            pixel_error,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

    heatmap_array = heatmap.squeeze().cpu().numpy()
    prediction = (
        "defective" if image_score > IMAGE_THRESHOLD else "normal"
    )

    return {
        "filename": file.filename,
        "prediction": prediction,
        "anomaly_score": image_score,
        "image_threshold": IMAGE_THRESHOLD,
        "pixel_threshold": PIXEL_THRESHOLD,
        "original_width": width,
        "original_height": height,
        "heatmap_width": width,
        "heatmap_height": height,
        "heatmap": heatmap_array.tolist(),
    }
