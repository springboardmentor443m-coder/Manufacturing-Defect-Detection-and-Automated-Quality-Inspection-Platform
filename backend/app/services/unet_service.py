"""U-Net defect segmentation service for Bottle, Metal Nut, and Tile.

Supports:
- Bottle: 4-stage U-Net (32-64-128-256-512 channels, DoubleConv + TransposedConv, threshold 0.85)
  matching `03-unet-training.ipynb` and `05-model-evaluation-comparison.ipynb`.
- Metal Nut & Tile: 4-stage Wide U-Net (64-128-256-512-1024 channels, `layers` + `output`)
  with category-specific thresholds and image sizes loaded from their checkpoints.
"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, Optional, Tuple, Union

import numpy as np

from app.services.inference_service import (
    InferenceResult,
    ModelNotLoadedError,
    get_expected_checkpoint_path,
)

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None


UNET_IMAGE_SIZE = (256, 256)
UNET_VALIDATED_THRESHOLD = 0.85
UNET_MODEL_VERSION = "bottle-unet-v1"
UNET_CATEGORY_VERSIONS = {
    "bottle": "bottle-unet-v1",
    "metal_nut": "metal_nut-unet-v1",
    "tile": "tile-unet-v1",
}
UNET_CALIBRATED_THRESHOLDS = {
    "bottle": {
        "image_threshold": UNET_VALIDATED_THRESHOLD,
        "pixel_threshold": UNET_VALIDATED_THRESHOLD,
    },
    "metal_nut": {
        "image_threshold": 0.50164753,
        "pixel_threshold": 0.20414446,
    },
    "tile": {
        "image_threshold": 0.68409260,
        "pixel_threshold": 0.25755405,
    },
}

if nn is not None:

    class DoubleConv(nn.Module):
        """Two 3x3 Conv-BatchNorm-ReLU blocks used in each Bottle U-Net stage."""

        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.conv(x)

    class UNet(nn.Module):
        """4-stage U-Net (32-64-128-256-512) matching 03-unet-training.ipynb."""

        def __init__(self):
            super().__init__()
            self.pool = nn.MaxPool2d(2)

            self.enc1 = DoubleConv(3, 32)
            self.enc2 = DoubleConv(32, 64)
            self.enc3 = DoubleConv(64, 128)
            self.enc4 = DoubleConv(128, 256)

            self.bottleneck = DoubleConv(256, 512)

            self.up4 = nn.ConvTranspose2d(512, 256, 2, stride=2)
            self.dec4 = DoubleConv(512, 256)

            self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
            self.dec3 = DoubleConv(256, 128)

            self.up2 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec2 = DoubleConv(128, 64)

            self.up1 = nn.ConvTranspose2d(64, 32, 2, stride=2)
            self.dec1 = DoubleConv(64, 32)

            self.final = nn.Conv2d(32, 1, kernel_size=1)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))

            b = self.bottleneck(self.pool(e4))

            d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

            return self.final(d1)

    class WideDoubleConv(nn.Module):
        """Two 3x3 Conv-BatchNorm-ReLU blocks used in Metal Nut / Tile U-Net."""

        def __init__(self, in_channels: int, out_channels: int):
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_channels, out_channels, 3, padding=1),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            )

        def forward(self, x):
            return self.layers(x)

    class WideUNet(nn.Module):
        """4-stage Wide U-Net (64-128-256-512-1024) for Metal Nut and Tile."""

        def __init__(self):
            super().__init__()
            self.pool = nn.MaxPool2d(2)

            self.enc1 = WideDoubleConv(3, 64)
            self.enc2 = WideDoubleConv(64, 128)
            self.enc3 = WideDoubleConv(128, 256)
            self.enc4 = WideDoubleConv(256, 512)

            self.bottleneck = WideDoubleConv(512, 1024)

            self.up4 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
            self.dec4 = WideDoubleConv(1024, 512)

            self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
            self.dec3 = WideDoubleConv(512, 256)

            self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
            self.dec2 = WideDoubleConv(256, 128)

            self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
            self.dec1 = WideDoubleConv(128, 64)

            self.output = nn.Conv2d(64, 1, kernel_size=1)

        def forward(self, x):
            e1 = self.enc1(x)
            e2 = self.enc2(self.pool(e1))
            e3 = self.enc3(self.pool(e2))
            e4 = self.enc4(self.pool(e3))

            b = self.bottleneck(self.pool(e4))

            d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
            d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
            d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
            d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

            return self.output(d1)


@dataclass
class _LoadedUNet:
    model: "nn.Module"
    device: "torch.device"
    image_threshold: float
    pixel_threshold: float
    image_size: int


_MODEL_CACHE: Dict[Tuple[str, str], _LoadedUNet] = {}


def _get_device() -> "torch.device":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def clear_unet_cache() -> None:
    """Clear cached U-Net models (useful for testing or checkpoint updates)."""
    _MODEL_CACHE.clear()


def _select_unet_architecture(state_dict: dict) -> "nn.Module":
    """Select the exact U-Net architecture matching the checkpoint state_dict keys."""
    if "enc1.layers.0.weight" in state_dict and "output.weight" in state_dict:
        return WideUNet()
    return UNet()


def _load_unet_bundle(category: str = "bottle") -> _LoadedUNet:
    """Load and cache the trained U-Net checkpoint, threshold, and image size."""
    if torch is None or nn is None:
        raise ModelNotLoadedError(
            "PyTorch is not installed. Install backend dependencies from requirements.txt."
        )
    if Image is None:
        raise ModelNotLoadedError(
            "Pillow is not installed. Install backend dependencies from requirements.txt."
        )

    checkpoint_path = get_expected_checkpoint_path(category, "unet")
    if not checkpoint_path.exists():
        raise ModelNotLoadedError(
            f"U-Net checkpoint not found at '{checkpoint_path}'. "
            f"Export 'unet_{category}.pth' from Kaggle and place it in models/{category}/."
        )

    cache_key = (category, str(checkpoint_path.resolve()))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    device = _get_device()
    loaded = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if isinstance(loaded, dict) and "state_dict" in loaded:
        state_dict = loaded["state_dict"]
    elif isinstance(loaded, dict) and "model_state_dict" in loaded:
        state_dict = loaded["model_state_dict"]
    else:
        state_dict = loaded

    model = _select_unet_architecture(state_dict).to(device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    norm_cat = category.lower()
    calibrated = UNET_CALIBRATED_THRESHOLDS.get(norm_cat)
    if isinstance(loaded, dict) and "image_threshold" in loaded and "pixel_threshold" in loaded:
        image_threshold = float(loaded["image_threshold"])
        pixel_threshold = float(loaded["pixel_threshold"])
    elif calibrated is not None:
        image_threshold = float(calibrated["image_threshold"])
        pixel_threshold = float(calibrated["pixel_threshold"])
    else:
        raise ModelNotLoadedError(
            f"No calibrated U-Net image/pixel thresholds configured for category '{category}'."
        )

    image_size = (
        int(loaded["image_size"])
        if isinstance(loaded, dict) and "image_size" in loaded
        else UNET_IMAGE_SIZE[0]
    )

    bundle = _LoadedUNet(
        model=model,
        device=device,
        image_threshold=image_threshold,
        pixel_threshold=pixel_threshold,
        image_size=image_size,
    )
    _MODEL_CACHE[cache_key] = bundle
    return bundle


def load_unet_model(category: str = "bottle") -> Tuple[Union["UNet", "WideUNet"], "torch.device"]:
    """Load and cache the trained U-Net checkpoint for the requested category."""
    bundle = _load_unet_bundle(category=category)
    return bundle.model, bundle.device


IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMAGENET_NORMALIZED_CATEGORIES = {"metal_nut", "tile"}


def preprocess_for_unet(
    image_path: Path,
    image_size: int = UNET_IMAGE_SIZE[0],
    normalize_imagenet: bool = False,
) -> "torch.Tensor":
    """Preprocess image for U-Net.

    - Bottle (Notebooks 02/03/05): RGB, 256x256 bilinear, [0, 1] float32.
    - Metal Nut & Tile (Notebooks 06/07/08/09): RGB, 256x256 bilinear, [0, 1] + ImageNet normalization.
    """
    with Image.open(image_path) as img:
        rgb = img.convert("RGB").resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    if normalize_imagenet:
        arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    return tensor


def predict_unet(
    image_path: Path,
    category: str = "bottle",
    threshold: Optional[float] = None,
) -> InferenceResult:
    """Run U-Net inference on an image and return standardized InferenceResult."""
    bundle = _load_unet_bundle(category=category)
    image_threshold = bundle.image_threshold if threshold is None else float(threshold)
    pixel_threshold = bundle.pixel_threshold if threshold is None else float(threshold)
    use_imagenet_norm = category.lower() in IMAGENET_NORMALIZED_CATEGORIES
    input_tensor = preprocess_for_unet(
        image_path,
        image_size=bundle.image_size,
        normalize_imagenet=use_imagenet_norm,
    ).to(bundle.device)

    start = time.perf_counter()
    with torch.no_grad():
        logits = bundle.model(input_tensor)
        prob_map = torch.sigmoid(logits).squeeze().detach().cpu().numpy().astype(np.float32)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    binary_mask = (prob_map >= pixel_threshold).astype(np.uint8)
    image_score = float(prob_map.max())
    model_version = UNET_CATEGORY_VERSIONS.get(
        category.lower(), f"{category.lower()}-unet-v1"
    )

    return InferenceResult(
        model_name="unet",
        model_version=model_version,
        image_score=image_score,
        anomaly_map=prob_map,
        binary_mask=binary_mask,
        inference_time_ms=elapsed_ms,
        threshold_used=image_threshold,
        pixel_threshold_used=pixel_threshold,
    )
