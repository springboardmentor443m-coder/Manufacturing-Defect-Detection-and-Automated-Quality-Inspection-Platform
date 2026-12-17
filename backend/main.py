
from pathlib import Path
import io
import json

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile, Query
from fastapi.middleware.cors import CORSMiddleware

from ML.autoencoder import ConvAutoencoder
from ML.bottle_data import build_transform, model_checkpoint_path
from ML.patchcore import PatchCore
from ML.unet import UNet


ROOT = Path(__file__).resolve().parent.parent
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

AUTOENCODER_PATH = model_checkpoint_path(ROOT)
PATCHCORE_PATH = ROOT / "models" / "bottle_patchcore.pt"
PATCHCORE_THRESHOLD_PATH = ROOT / "results" / "patchcore" / "thresholds.json"
UNET_PATH = ROOT / "models" / "bottle_unet.pt"

app = FastAPI(
    title="VisionInspect-AI API",
    version="2.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://localhost:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

auto_checkpoint = torch.load(
    AUTOENCODER_PATH,
    map_location=DEVICE,
    weights_only=False,
)

autoencoder = ConvAutoencoder().to(DEVICE)
autoencoder.load_state_dict(auto_checkpoint["model_state_dict"])
autoencoder.eval()

AUTO_IMAGE_THRESHOLD = float(auto_checkpoint["image_threshold"])
AUTO_PIXEL_THRESHOLD = float(auto_checkpoint["pixel_threshold"])

if not PATCHCORE_PATH.exists():
    raise FileNotFoundError(f"PatchCore checkpoint not found: {PATCHCORE_PATH}")

if not PATCHCORE_THRESHOLD_PATH.exists():
    raise FileNotFoundError(
        f"PatchCore threshold file not found: {PATCHCORE_THRESHOLD_PATH}"
    )

with PATCHCORE_THRESHOLD_PATH.open("r", encoding="utf-8") as file:
    patch_thresholds = json.load(file)

PATCH_IMAGE_THRESHOLD = float(patch_thresholds["image_threshold"])

# Experimental 99th-percentile threshold calibrated using normal validation images.
PATCH_PIXEL_THRESHOLD = 0.31928664237260795

patchcore = PatchCore(
    device=str(DEVICE),
    pretrained=True,
)

patchcore.load_memory_bank(PATCHCORE_PATH)
patchcore.encoder.eval()

if not UNET_PATH.exists():
    raise FileNotFoundError(f"U-Net checkpoint not found: {UNET_PATH}")

unet_checkpoint = torch.load(
    UNET_PATH,
    map_location="cpu",
    weights_only=False,
)

required_unet_metadata = {
    "architecture": "UNet",
    "category": "bottle",
    "base_channels": 32,
    "image_size": 128,
    "normalization": "resize_128_totensor_0_1",
    "official_mvtec_benchmark": False,
    "test_samples_used_for_training_threshold_or_checkpoint": False,
    "best_epoch": 48,
    "checkpoint_selected_by": "lowest validation loss",
}

for key, expected_value in required_unet_metadata.items():
    actual_value = unet_checkpoint.get(key)
    if actual_value != expected_value:
        raise RuntimeError(
            f"Invalid U-Net checkpoint metadata for '{key}': "
            f"expected {expected_value!r}, got {actual_value!r}."
        )

if "model_state_dict" not in unet_checkpoint:
    raise RuntimeError("U-Net checkpoint has no model_state_dict.")

unet = UNet(base_channels=32)
unet.load_state_dict(unet_checkpoint["model_state_dict"])
unet.eval()

UNET_DEVICE = torch.device("cpu")
UNET_PROBABILITY_THRESHOLD = 0.5

TRANSFORM = build_transform()


@app.get("/")
def home():
    return {
        "message": "VisionInspect-AI API is running",
        "category": "bottle",
        "available_models": ["autoencoder", "patchcore", "unet"],
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "models_loaded": {
            "autoencoder": True,
            "patchcore": patchcore.memory_bank is not None,
            "unet": True,
        },
        "device": str(DEVICE),
    }


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Query("autoencoder", alias="model"),
):
    if model_name not in {"autoencoder", "patchcore", "unet"}:
        raise HTTPException(
            status_code=400,
            detail="Model must be 'autoencoder', 'patchcore', or 'unet'.",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="Please upload an image.",
        )

    contents = await file.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty.",
        )

    try:
        with Image.open(io.BytesIO(contents)) as image:
            original = image.convert("RGB")
            width, height = original.size
            tensor = TRANSFORM(original).unsqueeze(0).to(DEVICE)

    except (OSError, UnidentifiedImageError):
        raise HTTPException(
            status_code=400,
            detail="Invalid image file.",
        )

    if model_name == "unet":
        unet_tensor = TRANSFORM(original).unsqueeze(0).to(UNET_DEVICE)

        with torch.inference_mode():
            logits = unet(unet_tensor)
            probabilities = torch.sigmoid(logits)

        if not torch.isfinite(probabilities).all().item():
            raise HTTPException(
                status_code=500,
                detail="U-Net produced non-finite probabilities.",
            )

        binary_mask = (
            probabilities >= UNET_PROBABILITY_THRESHOLD
        ).to(torch.uint8)

        probability_map = probabilities.squeeze(0).squeeze(0).numpy()
        mask_array = binary_mask.squeeze(0).squeeze(0).numpy()

        defect_pixel_count = int(binary_mask.sum().item())
        total_pixels = int(binary_mask.numel())
        defect_pixel_fraction = defect_pixel_count / total_pixels
        max_defect_probability = float(probabilities.max().item())

        prediction = (
            "defective" if defect_pixel_count > 0 else "normal"
        )

        return {
            "filename": file.filename,
            "model": "unet",
            "prediction": prediction,
            "result_type": "experimental_segmentation",
            "experimental": True,
            "official_mvtec_benchmark": False,
            "probability_threshold": UNET_PROBABILITY_THRESHOLD,
            "threshold_tuned_on_test_masks": False,
            "note": (
                "Experimental U-Net segmentation. The model was trained "
                "on 37 images from an internal split of labeled MVTec "
                "bottle test images. These results are not an untouched "
                "official MVTec benchmark. Prediction is based on whether "
                "at least one pixel reaches the probability threshold."
            ),
            "original_width": width,
            "original_height": height,
            "probability_map_width": 128,
            "probability_map_height": 128,
            "probability_map": probability_map.tolist(),
            "mask_width": 128,
            "mask_height": 128,
            "defect_mask": mask_array.tolist(),
            "defect_pixel_count": defect_pixel_count,
            "defect_pixel_fraction": defect_pixel_fraction,
            "max_defect_probability": max_defect_probability,
        }

    with torch.inference_mode():

        if model_name == "autoencoder":
            reconstruction = autoencoder(tensor)

            squared_error = (reconstruction - tensor) ** 2

            image_score = float(squared_error.mean().item())

            pixel_error = squared_error.mean(
                dim=1,
                keepdim=True,
            )

            heatmap = F.interpolate(
                pixel_error,
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )

            image_threshold = AUTO_IMAGE_THRESHOLD
            pixel_threshold = AUTO_PIXEL_THRESHOLD

        else:
            output = patchcore.predict(tensor)

            image_score = float(
                output["anomaly_scores"][0].item()
            )

            heatmap = F.interpolate(
                output["heatmaps"],
                size=(height, width),
                mode="bilinear",
                align_corners=False,
            )

            image_threshold = PATCH_IMAGE_THRESHOLD
            pixel_threshold = PATCH_PIXEL_THRESHOLD

    heatmap_array = heatmap.squeeze().cpu().numpy()

    prediction = (
        "defective"
        if image_score > image_threshold
        else "normal"
    )

    return {
        "filename": file.filename,
        "model": model_name,
        "prediction": prediction,
        "anomaly_score": image_score,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "original_width": width,
        "original_height": height,
        "heatmap_width": width,
        "heatmap_height": height,
        "heatmap": heatmap_array.tolist(),
    }
