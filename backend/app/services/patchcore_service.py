"""PatchCore anomaly detection service matching Notebooks 04 and 05.

Reproduces the ResNet18 FeatureExtractor (layer2 + layer3), L2-normalized
patch embeddings, nearest-neighbor memory bank scoring via torch.cdist,
ImageNet normalization, and saved validation thresholds.
"""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Dict, Tuple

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
    import torch.nn.functional as F
    from torchvision import models, transforms
except ImportError:  # pragma: no cover
    torch = None
    nn = None
    F = None
    models = None
    transforms = None


PATCHCORE_DEFAULT_IMAGE_SIZE = 256
PATCHCORE_DEFAULT_IMAGE_THRESHOLD = 0.63421506
PATCHCORE_DEFAULT_PIXEL_THRESHOLD = 0.44552332
PATCHCORE_CATEGORY_VERSIONS = {
    "bottle": "bottle-resnet18-v1",
    "metal_nut": "metal_nut-resnet18-v1",
    "tile": "tile-resnet18-v1",
}

if nn is not None:

    class FeatureExtractor(nn.Module):
        """ResNet18 multi-scale feature extractor matching Notebook 04 & 05."""

        def __init__(self, backbone):
            super().__init__()
            self.conv1 = backbone.conv1
            self.bn1 = backbone.bn1
            self.relu = backbone.relu
            self.maxpool = backbone.maxpool
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3

        def forward(self, x):
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)
            x = self.layer1(x)

            feature2 = self.layer2(x)
            feature3 = self.layer3(feature2)

            feature2 = F.interpolate(
                feature2,
                size=feature3.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
            return torch.cat([feature2, feature3], dim=1)


@dataclass
class _LoadedPatchCore:
    feature_extractor: "FeatureExtractor"
    memory_bank: "torch.Tensor"
    image_threshold: float
    pixel_threshold: float
    image_size: int
    device: "torch.device"


_MODEL_CACHE: Dict[Tuple[str, str], _LoadedPatchCore] = {}


def clear_patchcore_cache() -> None:
    """Clear cached PatchCore models (useful for testing or checkpoint updates)."""
    _MODEL_CACHE.clear()


def _get_device() -> "torch.device":
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_patchcore_model(category: str = "bottle") -> _LoadedPatchCore:
    """Load and cache the PatchCore backbone, memory bank, and thresholds."""
    if torch is None or nn is None or models is None or transforms is None:
        raise ModelNotLoadedError(
            "PyTorch and Torchvision are required. Install backend dependencies from requirements.txt."
        )
    if Image is None:
        raise ModelNotLoadedError(
            "Pillow is required. Install backend dependencies from requirements.txt."
        )

    checkpoint_path = get_expected_checkpoint_path(category, "patchcore")
    if not checkpoint_path.exists():
        raise ModelNotLoadedError(
            f"PatchCore checkpoint not found at '{checkpoint_path}'. "
            f"Export 'patchcore_{category}.pth' from Kaggle and place it in models/{category}/."
        )

    cache_key = (category, str(checkpoint_path.resolve()))
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    device = _get_device()
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    required_keys = {"backbone", "memory_bank"}
    if not isinstance(checkpoint, dict) or not required_keys.issubset(checkpoint.keys()):
        raise ModelNotLoadedError(
            f"Invalid PatchCore checkpoint format in '{checkpoint_path}'. "
            f"Expected keys: {sorted(required_keys)}."
        )

    backbone = models.resnet18(weights=None)
    feature_extractor = FeatureExtractor(backbone).to(device)
    feature_extractor.load_state_dict(checkpoint["backbone"])
    feature_extractor.eval()
    for param in feature_extractor.parameters():
        param.requires_grad = False

    memory_bank = checkpoint["memory_bank"].to(device)
    if category != "bottle" and (
        "image_threshold" not in checkpoint or "pixel_threshold" not in checkpoint
    ):
        raise ModelNotLoadedError(
            f"PatchCore checkpoint '{checkpoint_path}' is missing category-specific "
            f"'image_threshold' or 'pixel_threshold'."
        )
    image_threshold = float(
        checkpoint.get("image_threshold", PATCHCORE_DEFAULT_IMAGE_THRESHOLD)
    )
    pixel_threshold = float(
        checkpoint.get("pixel_threshold", PATCHCORE_DEFAULT_PIXEL_THRESHOLD)
    )
    image_size = int(checkpoint.get("image_size", PATCHCORE_DEFAULT_IMAGE_SIZE))

    loaded = _LoadedPatchCore(
        feature_extractor=feature_extractor,
        memory_bank=memory_bank,
        image_threshold=image_threshold,
        pixel_threshold=pixel_threshold,
        image_size=image_size,
        device=device,
    )
    _MODEL_CACHE[cache_key] = loaded
    return loaded


def preprocess_for_patchcore(image_path: Path, image_size: int) -> "torch.Tensor":
    """Reproduce Notebook 04/05 preprocessing: Resize, ToTensor, ImageNet Normalize."""
    transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )
    with Image.open(image_path) as img:
        rgb = img.convert("RGB")
        return transform(rgb).unsqueeze(0)


def predict_patchcore(
    image_path: Path,
    category: str = "bottle",
) -> InferenceResult:
    """Run PatchCore anomaly detection and return standardized InferenceResult."""
    loaded = load_patchcore_model(category=category)
    input_tensor = preprocess_for_patchcore(image_path, loaded.image_size).to(
        loaded.device
    )

    start = time.perf_counter()
    with torch.no_grad():
        features = loaded.feature_extractor(input_tensor)
        batch_size, channels, height, width = features.shape

        features = features.permute(0, 2, 3, 1).reshape(batch_size, -1, channels)
        features = F.normalize(features, p=2, dim=-1)

        distances = torch.cdist(features, loaded.memory_bank.unsqueeze(0))
        nearest_distances = distances.min(dim=-1).values

        anomaly_map = nearest_distances.reshape(batch_size, 1, height, width)
        anomaly_map = F.interpolate(
            anomaly_map,
            size=(loaded.image_size, loaded.image_size),
            mode="bilinear",
            align_corners=False,
        )
        anomaly_np = anomaly_map.squeeze().detach().cpu().numpy().astype(np.float32)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    image_score = float(anomaly_np.max())
    binary_mask = (anomaly_np >= loaded.pixel_threshold).astype(np.uint8)

    model_version = PATCHCORE_CATEGORY_VERSIONS.get(
        category.lower(), f"{category.lower()}-resnet18-v1"
    )
    return InferenceResult(
        model_name="patchcore",
        model_version=model_version,
        image_score=image_score,
        anomaly_map=anomaly_np,
        binary_mask=binary_mask,
        inference_time_ms=elapsed_ms,
        threshold_used=loaded.image_threshold,
        pixel_threshold_used=loaded.pixel_threshold,
    )
