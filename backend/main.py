from pathlib import Path
from datetime import datetime, timedelta, timezone
import base64
import gc
import io
import json
import math
import os
import threading
import time

import jwt
import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from jwt import InvalidTokenError
from PIL import Image, UnidentifiedImageError
from pwdlib import PasswordHash
from pydantic import BaseModel
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    Query,
    Depends,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordBearer
from torchvision import transforms

from ML.autoencoder import ConvAutoencoder
from ML.patchcore import PatchCore
from ML.unet import UNet


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

USERNAME = os.getenv("VISIONINSPECT_USERNAME")
PASSWORD_HASH = os.getenv("VISIONINSPECT_PASSWORD_HASH")
SECRET_KEY = os.getenv("VISIONINSPECT_SECRET_KEY")

if not USERNAME or not PASSWORD_HASH or not SECRET_KEY:
    raise RuntimeError(
        "Authentication configuration missing. "
        "Check the environment variables."
    )

ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

# When set to "1", only one model stays in memory at a time (lower RAM, slower).
# By default locally, models are lazy-loaded once and cached to avoid repeated reloads.
LOW_MEMORY_MODE = os.getenv("VISIONINSPECT_LOW_MEMORY_MODE", "0") == "1"

password_hasher = PasswordHash.recommended()
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/auth/login")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
UNET_DEVICE = torch.device("cpu")

AUTOENCODER_PATH = ROOT / "models" / "bottle_autoencoder.pt"
PATCHCORE_PATH = ROOT / "models" / "bottle_patchcore.pt"
PATCHCORE_THRESHOLD_PATH = ROOT / "results" / "patchcore" / "thresholds.json"
UNET_PATH = ROOT / "models" / "bottle_unet.pt"

IMAGE_SIZE = 128
VISUAL_SIZE = 256
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Existing preprocessing pipeline shared by all three trained bottle models.
TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
    transforms.ToTensor(),
])

# Existing trained/calibrated thresholds preserved verbatim.
UNET_PROBABILITY_THRESHOLD = 0.5
PATCH_PIXEL_THRESHOLD = 0.31928664237260795

MODEL_ORDER = ("autoencoder", "patchcore", "unet")

REQUIRED_UNET_METADATA = {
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

UNET_NOTE = (
    "Experimental U-Net segmentation. The model was trained on 37 images "
    "from an internal split of labeled MVTec bottle test images (13 val, "
    "13 test held out). These results are not an untouched official MVTec "
    "benchmark. Prediction is based on whether at least one pixel reaches "
    "the 0.5 probability threshold."
)

RULE_NAME = "Conservative Anomaly Consensus (AE + PatchCore OR Rule)"
RULE_EXPLANATION = (
    "Raw scores from Autoencoder (MSE), PatchCore (feature distance), and "
    "U-Net (sigmoid pixel probability) use incompatible scales and are not "
    "averaged. The overall verdict combines the two official normal-trained "
    "anomaly detectors: if either Autoencoder or PatchCore flags a product "
    "as defective, the overall verdict is DEFECTIVE (conservative quality-"
    "control policy to avoid shipping broken bottles); if both predict "
    "normal, the overall verdict is NORMAL. U-Net is displayed alongside "
    "as experimental defect segmentation and does not override the official "
    "anomaly detectors."
)


# --------------------------------------------------
# CONTROLLED LAZY MODEL LOADING & CACHING
# --------------------------------------------------

MODEL_CACHE: dict[str, tuple[object, dict[str, float]]] = {}
MODEL_LOCK = threading.RLock()


def release_cached_models(except_name: str | None = None) -> None:
    keys_to_drop = [k for k in MODEL_CACHE if k != except_name]
    for key in keys_to_drop:
        MODEL_CACHE.pop(key, None)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_autoencoder() -> tuple[ConvAutoencoder, dict[str, float]]:
    if not AUTOENCODER_PATH.is_file():
        raise FileNotFoundError(
            f"Autoencoder checkpoint not found: {AUTOENCODER_PATH}"
        )

    checkpoint = torch.load(
        AUTOENCODER_PATH,
        map_location=DEVICE,
        weights_only=False,
    )

    model = ConvAutoencoder().to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    meta = {
        "image_threshold": float(checkpoint["image_threshold"]),
        "pixel_threshold": float(checkpoint["pixel_threshold"]),
    }

    del checkpoint
    gc.collect()
    return model, meta


def load_patchcore() -> tuple[PatchCore, dict[str, float]]:
    if not PATCHCORE_PATH.is_file():
        raise FileNotFoundError(
            f"PatchCore checkpoint not found: {PATCHCORE_PATH}"
        )

    if not PATCHCORE_THRESHOLD_PATH.is_file():
        raise FileNotFoundError(
            f"PatchCore threshold file not found: {PATCHCORE_THRESHOLD_PATH}"
        )

    with PATCHCORE_THRESHOLD_PATH.open("r", encoding="utf-8") as file:
        thresholds = json.load(file)

    model = PatchCore(
        device=str(DEVICE),
        pretrained=True,
    )
    model.load_memory_bank(PATCHCORE_PATH)
    model.encoder.eval()

    meta = {
        "image_threshold": float(thresholds["image_threshold"]),
        "pixel_threshold": PATCH_PIXEL_THRESHOLD,
    }
    return model, meta


def load_unet() -> tuple[UNet, dict[str, float]]:
    if not UNET_PATH.is_file():
        raise FileNotFoundError(
            f"U-Net checkpoint not found: {UNET_PATH}"
        )

    checkpoint = torch.load(
        UNET_PATH,
        map_location="cpu",
        weights_only=False,
    )

    for key, expected_value in REQUIRED_UNET_METADATA.items():
        actual_value = checkpoint.get(key)
        if actual_value != expected_value:
            raise RuntimeError(
                f"Invalid U-Net checkpoint metadata for '{key}': "
                f"expected {expected_value!r}, got {actual_value!r}."
            )

    if "model_state_dict" not in checkpoint:
        raise RuntimeError("U-Net checkpoint has no model_state_dict.")

    model = UNet(base_channels=32).to(UNET_DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    meta = {"probability_threshold": UNET_PROBABILITY_THRESHOLD}

    del checkpoint
    gc.collect()
    return model, meta


def get_model_entry(model_name: str) -> tuple[object, dict[str, float]]:
    """Lazy-load a model and its calibrated thresholds. Caller must hold MODEL_LOCK."""
    if model_name in MODEL_CACHE:
        return MODEL_CACHE[model_name]

    if LOW_MEMORY_MODE:
        release_cached_models(except_name=model_name)

    if model_name == "autoencoder":
        entry = load_autoencoder()
    elif model_name == "patchcore":
        entry = load_patchcore()
    elif model_name == "unet":
        entry = load_unet()
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    MODEL_CACHE[model_name] = entry
    return entry


def get_checkpoint_availability() -> dict[str, bool]:
    return {
        "autoencoder": AUTOENCODER_PATH.is_file(),
        "patchcore": PATCHCORE_PATH.is_file() and PATCHCORE_THRESHOLD_PATH.is_file(),
        "unet": UNET_PATH.is_file(),
    }


# --------------------------------------------------
# VISUALIZATION HELPERS (NUMPY + PILLOW -> PNG DATA URL)
# --------------------------------------------------

def encode_png_data_url(rgb_array: np.ndarray) -> str:
    image = Image.fromarray(rgb_array.astype(np.uint8), mode="RGB")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def apply_jet_colormap(norm: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to an RGB jet-like colormap (H, W, 3) uint8."""
    v = np.clip(norm, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * v - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * v - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * v - 1.0), 0.0, 1.0)
    rgb = np.stack([r, g, b], axis=-1) * 255.0
    return np.clip(rgb, 0, 255).astype(np.uint8)


def build_heatmap_and_overlay(
    score_map: np.ndarray,
    base_image: Image.Image,
    vmax: float,
    vmin: float = 0.0,
    alpha_strength: float = 0.55,
    highlight_threshold: float | None = None,
) -> tuple[str, str]:
    """Return (heatmap_png_data_url, overlay_png_data_url) resized to VISUAL_SIZE."""
    map_h, map_w = score_map.shape
    aspect = base_image.width / max(base_image.height, 1)
    if aspect >= 1.0:
        out_w = VISUAL_SIZE
        out_h = max(1, round(VISUAL_SIZE / aspect))
    else:
        out_h = VISUAL_SIZE
        out_w = max(1, round(VISUAL_SIZE * aspect))

    tensor = torch.from_numpy(score_map.astype(np.float32)).view(1, 1, map_h, map_w)
    resized = (
        F.interpolate(tensor, size=(out_h, out_w), mode="bilinear", align_corners=False)
        .squeeze(0)
        .squeeze(0)
        .numpy()
    )

    denom = max(float(vmax) - float(vmin), 1e-12)
    norm = np.clip((resized - float(vmin)) / denom, 0.0, 1.0)
    heat_rgb = apply_jet_colormap(norm)

    base_resized = np.asarray(
        base_image.resize((out_w, out_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )

    # Weight alpha more strongly on hotter pixels so normal areas stay readable.
    if highlight_threshold is not None and vmax > vmin:
        norm_thresh = np.clip((highlight_threshold - vmin) / denom, 0.0, 1.0)
        emphasis = np.clip((norm - norm_thresh * 0.5) / max(1.0 - norm_thresh * 0.5, 1e-6), 0.0, 1.0)
        alpha = (0.12 + emphasis * (alpha_strength + 0.15))[..., None]
    else:
        alpha = (norm * alpha_strength + 0.08)[..., None]

    overlay_rgb = base_resized * (1.0 - alpha) + heat_rgb.astype(np.float32) * alpha
    overlay_rgb = np.clip(overlay_rgb, 0, 255).astype(np.uint8)

    return encode_png_data_url(heat_rgb), encode_png_data_url(overlay_rgb)


def build_unet_visuals(
    prob_map: np.ndarray,
    binary_mask: np.ndarray,
    base_image: Image.Image,
) -> tuple[str, str, str]:
    """Return (probability_map_png, mask_png, overlay_png) data URLs."""
    aspect = base_image.width / max(base_image.height, 1)
    if aspect >= 1.0:
        out_w = VISUAL_SIZE
        out_h = max(1, round(VISUAL_SIZE / aspect))
    else:
        out_h = VISUAL_SIZE
        out_w = max(1, round(VISUAL_SIZE * aspect))

    prob_tensor = torch.from_numpy(prob_map.astype(np.float32)).view(1, 1, *prob_map.shape)
    prob_resized = (
        F.interpolate(prob_tensor, size=(out_h, out_w), mode="bilinear", align_corners=False)
        .squeeze(0)
        .squeeze(0)
        .numpy()
    )
    prob_rgb = apply_jet_colormap(np.clip(prob_resized, 0.0, 1.0))

    mask_tensor = torch.from_numpy(binary_mask.astype(np.float32)).view(1, 1, *binary_mask.shape)
    mask_resized = (
        F.interpolate(mask_tensor, size=(out_h, out_w), mode="nearest")
        .squeeze(0)
        .squeeze(0)
        .numpy()
    )
    mask_bool = mask_resized >= 0.5

    # Clean dark-slate background with high-contrast coral/red defect region
    mask_rgb = np.full((out_h, out_w, 3), (16, 29, 44), dtype=np.uint8)
    mask_rgb[mask_bool] = (239, 68, 68)

    # Overlay predicted mask onto the original image with a crisp semi-transparent tint
    base_resized = np.asarray(
        base_image.resize((out_w, out_h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    overlay = base_resized.copy()
    if mask_bool.any():
        tint = np.array([239.0, 68.0, 68.0], dtype=np.float32)
        overlay[mask_bool] = base_resized[mask_bool] * 0.42 + tint * 0.58

        # Subtle outline on mask boundaries for readability
        padded = np.pad(mask_bool, 1, mode="constant", constant_values=False)
        eroded = (
            padded[:-2, 1:-1]
            & padded[2:, 1:-1]
            & padded[1:-1, :-2]
            & padded[1:-1, 2:]
        )
        edge = mask_bool & ~eroded
        overlay[edge] = np.array([255.0, 235.0, 59.0], dtype=np.float32)

    return (
        encode_png_data_url(prob_rgb),
        encode_png_data_url(mask_rgb),
        encode_png_data_url(np.clip(overlay, 0, 255).astype(np.uint8)),
    )


def get_heatmap_dimensions(width: int, height: int) -> tuple[int, int]:
    scale = min(1.0, 450.0 / max(width, height))
    return (
        max(1, round(height * scale)),
        max(1, round(width * scale)),
    )


# --------------------------------------------------
# SINGLE-MODEL INFERENCE HELPERS
# --------------------------------------------------

def run_autoencoder_inference(
    original: Image.Image,
    input_tensor: torch.Tensor,
    include_visual_arrays: bool = False,
) -> dict:
    started = time.perf_counter()
    model, meta = get_model_entry("autoencoder")
    image_threshold = meta["image_threshold"]
    pixel_threshold = meta["pixel_threshold"]

    tensor = input_tensor.to(DEVICE)
    with torch.inference_mode():
        reconstruction = model(tensor)
        squared_error = (reconstruction - tensor) ** 2
        image_score = float(squared_error.mean().item())
        pixel_error = squared_error.mean(dim=1, keepdim=True)

        if not math.isfinite(image_score) or not torch.isfinite(pixel_error).all().item():
            raise RuntimeError("Autoencoder produced non-finite reconstruction error values.")

        pixel_map = pixel_error.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
        recon_np = (
            reconstruction.squeeze(0)
            .permute(1, 2, 0)
            .cpu()
            .numpy()
        )
        recon_rgb = np.clip(recon_np * 255.0, 0, 255).astype(np.uint8)

        heatmap_array = None
        heat_h = heat_w = None
        if include_visual_arrays:
            heat_h, heat_w = get_heatmap_dimensions(original.width, original.height)
            heatmap_big = F.interpolate(
                pixel_error,
                size=(heat_h, heat_w),
                mode="bilinear",
                align_corners=False,
            )
            heatmap_array = heatmap_big.squeeze().cpu().numpy().tolist()

    # Scale relative to max(observed max, calibrated pixel threshold) so normal
    # bottles do not stretch tiny background/edge errors into bright red alarms.
    vmax = max(float(pixel_map.max()), float(pixel_threshold))
    heatmap_png, overlay_png = build_heatmap_and_overlay(
        pixel_map,
        original,
        vmax=vmax,
        vmin=0.0,
        alpha_strength=0.58,
        highlight_threshold=pixel_threshold,
    )

    recon_img = Image.fromarray(recon_rgb, mode="RGB")
    aspect = original.width / max(original.height, 1)
    rw = VISUAL_SIZE if aspect >= 1.0 else max(1, round(VISUAL_SIZE * aspect))
    rh = VISUAL_SIZE if aspect < 1.0 else max(1, round(VISUAL_SIZE / aspect))
    recon_resized = np.asarray(recon_img.resize((rw, rh), Image.Resampling.BILINEAR))
    recon_png = encode_png_data_url(recon_resized)

    prediction = "defective" if image_score > image_threshold else "normal"
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

    result = {
        "status": "ok",
        "model": "autoencoder",
        "name": "Autoencoder",
        "model_type": "Reconstruction-based anomaly detection",
        "experimental": False,
        "prediction": prediction,
        "anomaly_score": image_score,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "heatmap_width": rw,
        "heatmap_height": rh,
        "heatmap_image": heatmap_png,
        "overlay_image": overlay_png,
        "reconstruction_image": recon_png,
        "execution_time_ms": elapsed_ms,
        "error": None,
    }
    if include_visual_arrays:
        result["heatmap_array"] = heatmap_array
        result["array_width"] = heat_w
        result["array_height"] = heat_h
    return result


def run_patchcore_inference(
    original: Image.Image,
    input_tensor: torch.Tensor,
    include_visual_arrays: bool = False,
) -> dict:
    started = time.perf_counter()
    model, meta = get_model_entry("patchcore")
    image_threshold = meta["image_threshold"]
    pixel_threshold = meta["pixel_threshold"]

    tensor = input_tensor.to(DEVICE)
    with torch.inference_mode():
        output = model.predict(tensor)
        image_score = float(output["anomaly_scores"][0].item())
        heatmaps_tensor = output["heatmaps"]

        if not math.isfinite(image_score) or not torch.isfinite(heatmaps_tensor).all().item():
            raise RuntimeError("PatchCore produced non-finite anomaly scores.")

        pixel_map = heatmaps_tensor.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)

        heatmap_array = None
        heat_h = heat_w = None
        if include_visual_arrays:
            heat_h, heat_w = get_heatmap_dimensions(original.width, original.height)
            heatmap_big = F.interpolate(
                heatmaps_tensor,
                size=(heat_h, heat_w),
                mode="bilinear",
                align_corners=False,
            )
            heatmap_array = heatmap_big.squeeze().cpu().numpy().tolist()

    # Keep visual color range anchored at pixel threshold so normal bottles stay cool.
    vmax = max(float(pixel_map.max()), float(pixel_threshold), float(image_threshold))
    heatmap_png, overlay_png = build_heatmap_and_overlay(
        pixel_map,
        original,
        vmax=vmax,
        vmin=0.0,
        alpha_strength=0.60,
        highlight_threshold=pixel_threshold,
    )

    aspect = original.width / max(original.height, 1)
    rw = VISUAL_SIZE if aspect >= 1.0 else max(1, round(VISUAL_SIZE * aspect))
    rh = VISUAL_SIZE if aspect < 1.0 else max(1, round(VISUAL_SIZE / aspect))

    prediction = "defective" if image_score > image_threshold else "normal"
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

    result = {
        "status": "ok",
        "model": "patchcore",
        "name": "PatchCore",
        "model_type": "Feature-based anomaly detection",
        "experimental": False,
        "prediction": prediction,
        "anomaly_score": image_score,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "heatmap_width": rw,
        "heatmap_height": rh,
        "heatmap_image": heatmap_png,
        "overlay_image": overlay_png,
        "execution_time_ms": elapsed_ms,
        "error": None,
    }
    if include_visual_arrays:
        result["heatmap_array"] = heatmap_array
        result["array_width"] = heat_w
        result["array_height"] = heat_h
    return result


def run_unet_inference(
    original: Image.Image,
    input_tensor: torch.Tensor,
    include_visual_arrays: bool = False,
) -> dict:
    started = time.perf_counter()
    model, meta = get_model_entry("unet")
    threshold = meta["probability_threshold"]

    tensor = input_tensor.to(UNET_DEVICE)
    with torch.inference_mode():
        logits = model(tensor)
        probabilities = torch.sigmoid(logits)

    if not torch.isfinite(probabilities).all().item():
        raise RuntimeError("U-Net produced non-finite probabilities.")

    binary_mask = (probabilities >= threshold).to(torch.uint8)
    prob_map = probabilities.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    mask_array = binary_mask.squeeze(0).squeeze(0).cpu().numpy().astype(np.uint8)

    defect_pixel_count = int(binary_mask.sum().item())
    total_pixels = int(binary_mask.numel())
    defect_pixel_fraction = defect_pixel_count / total_pixels
    defect_percentage = round(defect_pixel_fraction * 100.0, 2)
    max_defect_probability = float(probabilities.max().item())

    prob_png, mask_png, overlay_png = build_unet_visuals(prob_map, mask_array, original)
    prediction = "defective" if defect_pixel_count > 0 else "normal"
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 1)

    result = {
        "status": "ok",
        "model": "unet",
        "name": "U-Net",
        "model_type": "Supervised defect segmentation",
        "result_type": "experimental_segmentation",
        "experimental": True,
        "official_mvtec_benchmark": False,
        "prediction": prediction,
        "probability_threshold": threshold,
        "threshold_tuned_on_test_masks": False,
        "defect_pixel_count": defect_pixel_count,
        "total_pixels": total_pixels,
        "defect_pixel_fraction": defect_pixel_fraction,
        "defect_percentage": defect_percentage,
        "max_defect_probability": max_defect_probability,
        "probability_map_image": prob_png,
        "mask_image": mask_png,
        "overlay_image": overlay_png,
        "mask_width": 128,
        "mask_height": 128,
        "note": UNET_NOTE,
        "execution_time_ms": elapsed_ms,
        "error": None,
    }
    if include_visual_arrays:
        result["probability_map"] = prob_map.tolist()
        result["defect_mask"] = mask_array.tolist()
    return result


def build_error_result(model_name: str, exc: Exception) -> dict:
    labels = {
        "autoencoder": ("Autoencoder", "Reconstruction-based anomaly detection", False),
        "patchcore": ("PatchCore", "Feature-based anomaly detection", False),
        "unet": ("U-Net", "Supervised defect segmentation", True),
    }
    name, model_type, experimental = labels[model_name]
    return {
        "status": "error",
        "model": model_name,
        "name": name,
        "model_type": model_type,
        "experimental": experimental,
        "prediction": None,
        "execution_time_ms": None,
        "error": f"{type(exc).__name__}: {exc}",
    }


def compute_overall_verdict(model_results: dict[str, dict]) -> dict:
    succeeded = [m for m in MODEL_ORDER if model_results[m]["status"] == "ok"]
    failed = [m for m in MODEL_ORDER if model_results[m]["status"] != "ok"]
    complete = len(failed) == 0

    ae = model_results["autoencoder"]
    pc = model_results["patchcore"]
    un = model_results["unet"]

    ae_pred = ae["prediction"] if ae["status"] == "ok" else None
    pc_pred = pc["prediction"] if pc["status"] == "ok" else None
    un_pred = un["prediction"] if un["status"] == "ok" else None

    primary_preds = [p for p in (ae_pred, pc_pred) if p is not None]

    if not primary_preds:
        overall_pred = "incomplete"
        agreement = "incomplete"
        disagreement = False
        disagreement_summary = (
            "Both primary anomaly detection models (Autoencoder and PatchCore) failed. "
            "Cannot determine an overall inspection verdict."
        )
    else:
        overall_pred = "defective" if "defective" in primary_preds else "normal"

        primary_disagree = len(set(primary_preds)) > 1
        all_preds = [p for p in (ae_pred, pc_pred, un_pred) if p is not None]
        any_disagree = len(set(all_preds)) > 1

        if primary_disagree:
            agreement = "disagreement"
            disagreement = True
            disagreement_summary = (
                f"Primary models disagree: Autoencoder predicted {ae_pred.upper()}, "
                f"PatchCore predicted {pc_pred.upper()}. Manual review recommended."
            )
            if un_pred is not None:
                disagreement_summary += f" Experimental U-Net predicted {un_pred.upper()}."
        elif not complete:
            agreement = "incomplete"
            disagreement = any_disagree
            available_primary = (
                "Autoencoder" if ae_pred is not None and pc_pred is None else
                "PatchCore" if pc_pred is not None and ae_pred is None else
                "Primary models"
            )
            disagreement_summary = (
                f"Incomplete inspection — failed model(s): {', '.join(failed)}. "
                f"{available_primary} predicted {overall_pred.upper()}."
            )
            if un_pred is not None and un_pred != overall_pred:
                disagreement_summary += (
                    f" Experimental U-Net predicted {un_pred.upper()}."
                )
        elif any_disagree and un_pred is not None:
            agreement = "experimental_divergence"
            disagreement = True
            disagreement_summary = (
                f"Primary models agree ({overall_pred.upper()}), while experimental "
                f"U-Net flagged {un_pred.upper()}."
            )
        else:
            agreement = "full_agreement"
            disagreement = False
            disagreement_summary = None

    return {
        "prediction": overall_pred,
        "status": "complete" if complete else "incomplete",
        "complete": complete,
        "agreement": agreement,
        "disagreement": disagreement,
        "disagreement_summary": disagreement_summary,
        "models_succeeded": succeeded,
        "models_failed": failed,
        "rule_name": RULE_NAME,
        "rule_explanation": RULE_EXPLANATION,
        "votes": {
            "autoencoder": ae_pred,
            "patchcore": pc_pred,
            "unet_experimental": un_pred,
        },
    }


def run_combined_inspection(filename: str | None, original: Image.Image) -> dict:
    started = time.perf_counter()
    input_tensor = TRANSFORM(original).unsqueeze(0)
    results: dict[str, dict] = {}

    with MODEL_LOCK:
        runners = {
            "autoencoder": run_autoencoder_inference,
            "patchcore": run_patchcore_inference,
            "unet": run_unet_inference,
        }
        for model_name in MODEL_ORDER:
            try:
                results[model_name] = runners[model_name](
                    original,
                    input_tensor,
                    include_visual_arrays=False,
                )
            except Exception as exc:
                results[model_name] = build_error_result(model_name, exc)
            finally:
                if LOW_MEMORY_MODE:
                    release_cached_models()

    overall = compute_overall_verdict(results)
    total_ms = round((time.perf_counter() - started) * 1000.0, 1)

    return {
        "filename": filename or "uploaded_image",
        "category": "bottle",
        "original_width": original.width,
        "original_height": original.height,
        "execution_time_ms": total_ms,
        "overall": overall,
        "models": results,
    }


async def read_and_validate_image(file: UploadFile) -> tuple[Image.Image, int]:
    if file is None or not file.filename:
        raise HTTPException(status_code=400, detail="Please upload an image file.")

    suffix = Path(file.filename).suffix.lower()
    content_type = (file.content_type or "").lower()
    valid_mime = content_type.startswith("image/")
    valid_ext = suffix in ALLOWED_EXTENSIONS

    if not valid_mime and not (content_type in ("", "application/octet-stream") and valid_ext):
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Please upload a PNG, JPG, JPEG, WEBP, BMP, or TIFF image.",
        )

    contents = await file.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(contents) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Image is too large. Maximum allowed size is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )

    try:
        with Image.open(io.BytesIO(contents)) as image:
            original = image.convert("RGB")
    except (OSError, UnidentifiedImageError):
        raise HTTPException(status_code=400, detail="Invalid or corrupted image file.")

    if original.width < 1 or original.height < 1:
        raise HTTPException(status_code=400, detail="Image has invalid dimensions.")

    return original, len(contents)


# --------------------------------------------------
# AUTHENTICATION
# --------------------------------------------------

class LoginRequest(BaseModel):
    username: str
    password: str


def create_access_token(username: str) -> str:
    expires = datetime.now(timezone.utc) + timedelta(
        minutes=ACCESS_TOKEN_EXPIRE_MINUTES
    )
    payload = {
        "sub": username,
        "exp": expires,
    }
    return jwt.encode(payload, SECRET_KEY, algorithm=ALGORITHM)


def get_current_user(token: str = Depends(oauth2_scheme)) -> str:
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired authentication token.",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username = payload.get("sub")
        if username != USERNAME:
            raise credentials_exception
        return username
    except InvalidTokenError:
        raise credentials_exception


# --------------------------------------------------
# FASTAPI APPLICATION
# --------------------------------------------------

app = FastAPI(
    title="VisionInspect-AI API",
    version="3.0.0",
    description=(
        "Manufacturing defect detection API running Autoencoder, PatchCore, "
        "and experimental U-Net on MVTec AD Bottle images."
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
        "http://localhost:4174",
        "http://127.0.0.1:4174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# BASIC ROUTES
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "VisionInspect-AI API is running",
        "version": "3.0.0",
        "category": "bottle",
        "available_models": list(MODEL_ORDER),
        "endpoints": ["/health", "/auth/login", "/inspect", "/predict"],
    }


@app.get("/health")
def health():
    availability = get_checkpoint_availability()
    all_available = all(availability.values())
    return {
        "status": "healthy" if all_available else "degraded",
        "models_available": availability,
        "models_loaded": {name: (name in MODEL_CACHE) for name in MODEL_ORDER},
        "low_memory_mode": LOW_MEMORY_MODE,
        "device": str(DEVICE),
    }


# --------------------------------------------------
# LOGIN
# --------------------------------------------------

@app.post("/auth/login")
def login(credentials: LoginRequest):
    if credentials.username != USERNAME:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
        )

    try:
        password_valid = password_hasher.verify(
            credentials.password,
            PASSWORD_HASH,
        )
    except Exception:
        password_valid = False

    if not password_valid:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password.",
        )

    access_token = create_access_token(credentials.username)
    return {
        "access_token": access_token,
        "token_type": "bearer",
        "expires_in": ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        "username": credentials.username,
    }


# --------------------------------------------------
# COMBINED INSPECTION (ALL THREE MODELS)
# --------------------------------------------------

@app.post("/inspect")
async def inspect_image(
    file: UploadFile = File(...),
    current_user: str = Depends(get_current_user),
):
    """Run Autoencoder, PatchCore, and experimental U-Net sequentially on one image."""
    original, _byte_size = await read_and_validate_image(file)
    return run_combined_inspection(file.filename, original)


# --------------------------------------------------
# BACKWARD-COMPATIBLE SINGLE-MODEL ENDPOINT
# --------------------------------------------------

@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    model_name: str = Query("all", alias="model"),
    current_user: str = Depends(get_current_user),
):
    """Run all models ('all') or a single model ('autoencoder', 'patchcore', 'unet')."""
    if model_name == "all":
        original, _byte_size = await read_and_validate_image(file)
        return run_combined_inspection(file.filename, original)

    if model_name not in MODEL_ORDER:
        raise HTTPException(
            status_code=400,
            detail="Model must be 'all', 'autoencoder', 'patchcore', or 'unet'.",
        )

    original, _byte_size = await read_and_validate_image(file)
    width, height = original.size
    input_tensor = TRANSFORM(original).unsqueeze(0)

    with MODEL_LOCK:
        try:
            if model_name == "unet":
                res = run_unet_inference(original, input_tensor, include_visual_arrays=True)
                return {
                    "filename": file.filename,
                    "model": "unet",
                    "prediction": res["prediction"],
                    "result_type": "experimental_segmentation",
                    "experimental": True,
                    "official_mvtec_benchmark": False,
                    "probability_threshold": res["probability_threshold"],
                    "threshold_tuned_on_test_masks": False,
                    "note": res["note"],
                    "original_width": width,
                    "original_height": height,
                    "probability_map_width": 128,
                    "probability_map_height": 128,
                    "probability_map": res["probability_map"],
                    "mask_width": 128,
                    "mask_height": 128,
                    "defect_mask": res["defect_mask"],
                    "defect_pixel_count": res["defect_pixel_count"],
                    "defect_pixel_fraction": res["defect_pixel_fraction"],
                    "max_defect_probability": res["max_defect_probability"],
                    "probability_map_image": res["probability_map_image"],
                    "mask_image": res["mask_image"],
                    "overlay_image": res["overlay_image"],
                }

            if model_name == "autoencoder":
                res = run_autoencoder_inference(original, input_tensor, include_visual_arrays=True)
            else:
                res = run_patchcore_inference(original, input_tensor, include_visual_arrays=True)

            return {
                "filename": file.filename,
                "model": model_name,
                "prediction": res["prediction"],
                "anomaly_score": res["anomaly_score"],
                "image_threshold": res["image_threshold"],
                "pixel_threshold": res["pixel_threshold"],
                "original_width": width,
                "original_height": height,
                "heatmap_width": res["array_width"],
                "heatmap_height": res["array_height"],
                "heatmap": res["heatmap_array"],
                "heatmap_image": res["heatmap_image"],
                "overlay_image": res["overlay_image"],
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(
                status_code=500,
                detail=f"{model_name} inference failed: {type(exc).__name__}: {exc}",
            )
        finally:
            if LOW_MEMORY_MODE:
                release_cached_models()
