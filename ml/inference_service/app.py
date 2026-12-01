#!/usr/bin/env python
"""
ml/inference_service/app.py
Phase 5 Part 1: FastAPI Inference Service for frozen MVTec AD `bottle` models
(U-Net v2 + PatchCore), running inside the ML `.venv` on port 8001.

Startup Contract:
  - Reads frozen settings from `ml/models/registry.json` (`bottle_unet_v2_frozen`
    and `bottle_patchcore_frozen`).
  - Recomputes SHA-256 hashes of both checkpoint files at startup and REFUSES TO
    START if either hash does not match the registry.
  - Loads both models once into GPU (if available) with warm-up.
"""

import hashlib
import io
import json
import sys
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional, cast

if sys.platform == "win32":
    try:
        if isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if isinstance(sys.stderr, io.TextIOWrapper):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import numpy as np
import segmentation_models_pytorch as smp
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from torchvision.transforms.v2 import Compose, Normalize, Resize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
REGISTRY_PATH = PROJECT_ROOT / "ml/models/registry.json"
OUTPUTS_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

MIN_IMAGE_DIM = 32
# Validation PatchCore scores: normal [19.90, 32.59], defective [51.25, 67.20]
OOD_SCORE_HIGH = 75.0
OOD_SCORE_LOW = 12.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_border_margin(arr: np.ndarray, margin: int = 4) -> np.ndarray:
    out = arr.copy()
    if margin > 0:
        out[:margin, :] = 0
        out[-margin:, :] = 0
        out[:, :margin] = 0
        out[:, -margin:] = 0
    return out


def extract_components(bin_mask: np.ndarray, prob_map: np.ndarray, min_area: int):
    """Apply 8-connected component filtering and extract per-component metadata."""
    if bin_mask.sum() == 0:
        return np.zeros_like(bin_mask), []

    mask_u8 = (bin_mask * 255).astype(np.uint8)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        cast(Any, mask_u8), connectivity=8
    )
    filtered = np.zeros_like(bin_mask)
    components = []
    h, w = bin_mask.shape
    total_px = float(h * w)

    for lbl in range(1, num_labels):
        area = int(stats[lbl, cv2.CC_STAT_AREA])
        if area >= min_area:
            comp_mask = labels == lbl
            filtered[comp_mask] = 1.0
            x = int(stats[lbl, cv2.CC_STAT_LEFT])
            y = int(stats[lbl, cv2.CC_STAT_TOP])
            bw = int(stats[lbl, cv2.CC_STAT_WIDTH])
            bh = int(stats[lbl, cv2.CC_STAT_HEIGHT])
            cx = float(centroids[lbl][0])
            cy = float(centroids[lbl][1])
            max_p = float(prob_map[comp_mask].max())
            components.append({
                "area_px": area,
                "area_percent": round(100.0 * area / total_px, 4),
                "bounding_box": {"xmin": x, "ymin": y, "xmax": x + bw - 1, "ymax": y + bh - 1},
                "centroid": {"x": round(cx, 2), "y": round(cy, 2)},
                "max_prob": round(max_p, 4),
            })

    # Sort largest component first
    components.sort(key=lambda c: c["area_px"], reverse=True)
    return filtered, components


def predict_unet_tta(
    model: torch.nn.Module, img_t: torch.Tensor, device: torch.device, use_amp: bool
) -> np.ndarray:
    variants = [
        img_t,
        torch.flip(img_t, dims=[3]),
        torch.flip(img_t, dims=[2]),
        torch.flip(img_t, dims=[2, 3]),
    ]
    probs_sum: torch.Tensor | None = None
    with torch.no_grad():
        for i, var in enumerate(variants):
            var = var.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(var)
            probs = torch.sigmoid(logits).cpu()
            if i == 1:
                probs = torch.flip(probs, dims=[3])
            elif i == 2:
                probs = torch.flip(probs, dims=[2])
            elif i == 3:
                probs = torch.flip(probs, dims=[2, 3])
            probs_sum = probs if probs_sum is None else probs_sum + probs
    assert probs_sum is not None
    return (probs_sum / 4.0)[0, 0].numpy()


class ModelBundle:
    """Holds both frozen models and verified registry metadata."""

    def __init__(self) -> None:
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.use_amp = torch.cuda.is_available()
        self.loaded = False
        self.hashes_match = False
        self.unet_meta: dict[str, Any] = {}
        self.pc_meta: dict[str, Any] = {}
        self.unet_model: Optional[torch.nn.Module] = None
        self.pc_model: Optional[PatchcoreModel] = None
        self.unet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.unet_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        self.pc_transform = Compose([
            Resize((256, 256), antialias=True),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def load_and_verify(self) -> None:
        if not REGISTRY_PATH.is_file():
            raise RuntimeError(f"Registry file not found at {REGISTRY_PATH}")

        with open(REGISTRY_PATH, "r", encoding="utf-8") as f:
            registry = json.load(f)

        unet_entry = next((e for e in registry if e.get("name") == "bottle_unet_v2_frozen"), None)
        pc_entry = next((e for e in registry if e.get("name") == "bottle_patchcore_frozen"), None)
        if unet_entry is None or pc_entry is None:
            raise RuntimeError("Frozen entries 'bottle_unet_v2_frozen' / 'bottle_patchcore_frozen' missing from registry.json")

        unet_ckpt_p = Path(unet_entry["checkpoint_path"])
        if not unet_ckpt_p.is_file():
            unet_ckpt_p = PROJECT_ROOT / unet_entry["checkpoint_path"]
        pc_ckpt_p = Path(pc_entry["checkpoint_path"])
        if not pc_ckpt_p.is_file():
            pc_ckpt_p = PROJECT_ROOT / pc_entry["checkpoint_path"]

        if not unet_ckpt_p.is_file() or not pc_ckpt_p.is_file():
            raise RuntimeError("One or more frozen checkpoint files do not exist on disk.")

        unet_sha_actual = sha256_file(unet_ckpt_p)
        pc_sha_actual = sha256_file(pc_ckpt_p)

        unet_match = unet_sha_actual == unet_entry["checkpoint_sha256"]
        pc_match = pc_sha_actual == pc_entry["checkpoint_sha256"]

        if not (unet_match and pc_match):
            raise RuntimeError(
                f"CHECKPOINT SHA-256 MISMATCH! Refusing to start.\n"
                f"  U-Net match={unet_match} (actual={unet_sha_actual}, expected={unet_entry['checkpoint_sha256']})\n"
                f"  PatchCore match={pc_match} (actual={pc_sha_actual}, expected={pc_entry['checkpoint_sha256']})"
            )

        self.hashes_match = True
        self.unet_meta = {
            "name": unet_entry["name"],
            "version": unet_entry["version"],
            "sha256": unet_sha_actual,
            "threshold": float(unet_entry["selected_threshold"]),
            "min_area": int(unet_entry["min_component_area"]),
            "border_margin": int(unet_entry["border_margin_px"]),
        }
        self.pc_meta = {
            "name": pc_entry["name"],
            "version": pc_entry["version"],
            "sha256": pc_sha_actual,
            "image_threshold": float(pc_entry["image_level_threshold"]),
            "pixel_threshold": float(pc_entry["pixel_level_threshold"]),
            "min_area": int(pc_entry["min_component_area"]),
            "border_margin": int(pc_entry["border_margin_px"]),
        }

        # Load U-Net v2
        unet_ckpt = torch.load(unet_ckpt_p, map_location=self.device)
        unet_m = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        unet_m.load_state_dict(unet_ckpt["model_state_dict"])
        unet_m.to(self.device).eval()
        self.unet_model = unet_m

        # Load PatchCore
        pc_ckpt = torch.load(pc_ckpt_p, map_location=self.device)
        pc_m = PatchcoreModel(
            layers=("layer2", "layer3"),
            backbone="wide_resnet50_2",
            pre_trained=False,
            num_neighbors=9,
        )
        pc_m.load_state_dict(pc_ckpt["model_state_dict"])
        pc_m.to(self.device).eval()
        self.pc_model = pc_m

        # GPU Warm-up
        dummy = torch.randn(1, 3, 256, 256)
        _ = predict_unet_tta(self.unet_model, dummy, self.device, self.use_amp)
        with torch.no_grad():
            _ = self.pc_model(dummy.to(self.device))
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        self.loaded = True
        print(f"[InferenceService] Models loaded & SHA-256 verified on {self.device} (AMP={self.use_amp})")


bundle = ModelBundle()


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle.load_and_verify()
    yield


app = FastAPI(
    title="VisionInspect AI — Bottle ML Inference Service",
    version="1.0.0",
    lifespan=lifespan,
)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")


@app.get("/health")
def health():
    if not bundle.loaded:
        raise HTTPException(status_code=503, detail="Models not loaded")
    return {
        "status": "healthy",
        "device": str(bundle.device),
        "cuda_available": torch.cuda.is_available(),
        "hashes_match_registry": bundle.hashes_match,
        "model_scope": "MVTec AD bottle only",
        "models": {
            "unet": bundle.unet_meta,
            "patchcore": bundle.pc_meta,
        },
    }


def _render_overlays(
    vis_rgb_u8: np.ndarray,
    unet_mask: np.ndarray,
    pc_amap: np.ndarray,
    pc_pix_thr: float,
    req_dir: Path,
    req_id: str,
) -> dict[str, str]:
    req_dir.mkdir(parents=True, exist_ok=True)
    vis_bgr = cv2.cvtColor(vis_rgb_u8, cv2.COLOR_RGB2BGR)

    # 1. U-Net mask overlay (green tint + contour)
    unet_ov = vis_bgr.copy()
    if unet_mask.sum() > 0:
        m_bool = unet_mask > 0
        unet_ov[m_bool] = (unet_ov[m_bool] * 0.45 + np.array([0, 220, 0]) * 0.55).astype(np.uint8)
        contours, _ = cv2.findContours(m_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(unet_ov, contours, -1, (0, 255, 0), 2)
    unet_p = req_dir / "unet_overlay.png"
    cv2.imwrite(str(unet_p), unet_ov)

    # 2. PatchCore heatmap overlay (fixed scale anchored around pixel threshold for comparability)
    norm_map = np.clip((pc_amap - 15.0) / max(pc_pix_thr * 1.8 - 15.0, 1.0), 0.0, 1.0)
    heat_u8 = (norm_map * 255).astype(np.uint8)
    heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
    pc_ov = cv2.addWeighted(vis_bgr, 0.55, heat_bgr, 0.45, 0)
    pc_p = req_dir / "patchcore_heatmap.png"
    cv2.imwrite(str(pc_p), pc_ov)

    # 3. Combined overlay (heatmap background + bright green U-Net mask boundary)
    comb_ov = cv2.addWeighted(vis_bgr, 0.65, heat_bgr, 0.35, 0)
    if unet_mask.sum() > 0:
        m_bool = unet_mask > 0
        comb_ov[m_bool] = (comb_ov[m_bool] * 0.45 + np.array([0, 255, 80]) * 0.55).astype(np.uint8)
        contours, _ = cv2.findContours(m_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(comb_ov, contours, -1, (0, 255, 0), 2)
    comb_p = req_dir / "combined_overlay.png"
    cv2.imwrite(str(comb_p), comb_ov)

    return {
        "unet_mask_path": str(unet_p),
        "patchcore_heatmap_path": str(pc_p),
        "combined_path": str(comb_p),
        "unet_mask_url": f"/outputs/{req_id}/unet_overlay.png",
        "patchcore_heatmap_url": f"/outputs/{req_id}/patchcore_heatmap.png",
        "combined_url": f"/outputs/{req_id}/combined_overlay.png",
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not bundle.loaded or bundle.unet_model is None or bundle.pc_model is None:
        raise HTTPException(status_code=503, detail="Models are not initialized.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Empty file uploaded.")

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img_raw:
            img_raw.verify()
        with Image.open(io.BytesIO(raw_bytes)) as img:
            orig_w, orig_h = img.size
            if orig_w < MIN_IMAGE_DIM or orig_h < MIN_IMAGE_DIM:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Image dimensions ({orig_w}x{orig_h}) are too small; minimum is {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}.",
                )
            img_rgb = img.convert("RGB")
            # U-Net preprocessing contract: RGB, 256x256, PIL BILINEAR, /255, ImageNet mean/std
            img_bil = img_rgb.resize((256, 256), Image.Resampling.BILINEAR)
            vis_rgb_u8 = np.array(img_bil, dtype=np.uint8)
            vis_arr = vis_rgb_u8.astype(np.float32) / 255.0
            unet_arr = (vis_arr - bundle.unet_mean) / bundle.unet_std
            unet_t = torch.from_numpy(unet_arr.transpose(2, 0, 1)).unsqueeze(0).float()

            # PatchCore preprocessing contract: RGB, torchvision Resize(256,256, antialias=True), no crop, /255, ImageNet mean/std
            pc_raw_t = torch.from_numpy(np.array(img_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)
            pc_t = bundle.pc_transform(pc_raw_t).unsqueeze(0)
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid or corrupt image file: {exc}",
        )

    # Inference (timed)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    unet_prob = predict_unet_tta(bundle.unet_model, unet_t, bundle.device, bundle.use_amp)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    unet_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    with torch.no_grad():
        pc_out = bundle.pc_model(pc_t.to(bundle.device))
        pc_score = float(pc_out.pred_score.cpu().item())
        pc_amap = pc_out.anomaly_map.squeeze().cpu().numpy()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    pc_ms = (time.perf_counter() - t1) * 1000.0

    # Post-processing (same 4px border margin and 100px min area as training)
    margin = bundle.unet_meta["border_margin"]
    unet_thr = bundle.unet_meta["threshold"]
    unet_min_area = bundle.unet_meta["min_area"]
    pc_img_thr = bundle.pc_meta["image_threshold"]
    pc_pix_thr = bundle.pc_meta["pixel_threshold"]

    unet_raw_bin = (unet_prob > unet_thr).astype(np.float32)
    unet_marg = apply_border_margin(unet_raw_bin, margin)
    unet_mask, components = extract_components(unet_marg, unet_prob, unet_min_area)

    unet_max_prob = float(unet_prob[margin:-margin, margin:-margin].max())
    pc_flag = bool(pc_score >= pc_img_thr)
    unet_flag = bool(len(components) > 0)

    # Fixed Decision Rule:
    # PatchCore flags -> FAIL; PatchCore passes & U-Net flags -> REVIEW; Neither -> PASS
    if pc_flag:
        decision = "FAIL"
    elif unet_flag:
        decision = "REVIEW"
    else:
        decision = "PASS"

    total_area_px = int(unet_mask.sum())
    area_percent = round(100.0 * total_area_px / float(256 * 256), 4)

    if total_area_px > 0:
        ys, xs = np.where(unet_mask > 0)
        overall_bbox = {
            "xmin": int(xs.min()),
            "ymin": int(ys.min()),
            "xmax": int(xs.max()),
            "ymax": int(ys.max()),
        }
        overall_centroid = {"x": round(float(xs.mean()), 2), "y": round(float(ys.mean()), 2)}
    else:
        overall_bbox = None
        overall_centroid = None

    # Out-of-domain warning check
    ood = False
    ood_warning: Optional[str] = None
    if pc_score > OOD_SCORE_HIGH or pc_score < OOD_SCORE_LOW:
        ood = True
        ood_warning = (
            f"PatchCore score ({pc_score:.2f}) is outside the MVTec AD bottle validation range "
            f"[{OOD_SCORE_LOW:.1f}, {OOD_SCORE_HIGH:.1f}]. Image may be out-of-domain or from a different camera setup."
        )

    req_id = uuid.uuid4().hex[:12]
    overlays = _render_overlays(
        vis_rgb_u8=vis_rgb_u8,
        unet_mask=unet_mask,
        pc_amap=pc_amap,
        pc_pix_thr=pc_pix_thr,
        req_dir=OUTPUTS_DIR / req_id,
        req_id=req_id,
    )

    return JSONResponse({
        "model_scope": "MVTec AD bottle only",
        "original_resolution": {"width": orig_w, "height": orig_h},
        "processed_resolution": {"width": 256, "height": 256},
        "decision": decision,
        "patchcore_score": round(pc_score, 4),
        "patchcore_threshold": pc_img_thr,
        "patchcore_flag": pc_flag,
        "unet_max_prob": round(unet_max_prob, 4),
        "unet_threshold": unet_thr,
        "unet_flag": unet_flag,
        "mask_area_px": total_area_px,
        "mask_area_percent": area_percent,
        "bounding_box": overall_bbox,
        "centroid": overall_centroid,
        "connected_component_count": len(components),
        "components": components,
        "out_of_domain": ood,
        "out_of_domain_warning": ood_warning,
        "inference_time_ms": {
            "unet_ms": round(unet_ms, 2),
            "patchcore_ms": round(pc_ms, 2),
            "total_ms": round(unet_ms + pc_ms, 2),
        },
        "model_versions": {
            "unet": bundle.unet_meta["version"],
            "patchcore": bundle.pc_meta["version"],
        },
        "overlays": overlays,
    })
