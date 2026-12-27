"""Unified inference interface for U-Net and PatchCore models.

Each model keeps its own preprocessing, forward pass, and checkpoint loading
in its dedicated service module (unet_service.py / patchcore_service.py), while
API routes call `predict(image_path, category, model_name)` through this facade.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from app.core.config import settings


class ModelNotLoadedError(RuntimeError):
    """Raised when a model checkpoint or ML runtime dependency is unavailable."""


@dataclass
class InferenceResult:
    """Common output contract returned by all defect detection models."""

    model_name: str
    model_version: str
    image_score: float
    anomaly_map: Any  # 2D numpy float32 array (H, W)
    binary_mask: Any  # 2D numpy uint8 array (H, W) with values {0, 1}
    inference_time_ms: float
    threshold_used: float
    pixel_threshold_used: Optional[float] = None


def get_expected_checkpoint_path(category: str, model_name: str) -> Path:
    """Return the expected checkpoint path under models/<category>/."""
    filename = f"{model_name}_{category}.pth"
    return Path(settings.MODELS_DIR) / category / filename


def predict(image_path: Path, category: str, model_name: str) -> InferenceResult:
    """Run defect detection using the requested model.

    Note: Model-specific services are integrated in Milestones 4 (U-Net) and
    5 (PatchCore). Never returns fabricated predictions if artifacts are absent.
    """
    checkpoint_path = get_expected_checkpoint_path(category, model_name)
    if not checkpoint_path.exists():
        raise ModelNotLoadedError(
            f"Trained model artifact '{checkpoint_path.name}' was not found at "
            f"'{checkpoint_path}'. Export it from Kaggle (/kaggle/working/"
            f"{checkpoint_path.name}) and place it in models/{category}/."
        )

    if model_name == "unet":
        try:
            from app.services.unet_service import predict_unet
        except ImportError as exc:
            raise ModelNotLoadedError(
                "U-Net inference service is not yet integrated (Milestone 4)."
            ) from exc
        return predict_unet(image_path=image_path, category=category)

    if model_name == "patchcore":
        try:
            from app.services.patchcore_service import predict_patchcore
        except ImportError as exc:
            raise ModelNotLoadedError(
                "PatchCore inference service is not yet integrated (Milestone 5)."
            ) from exc
        return predict_patchcore(image_path=image_path, category=category)

    raise ValueError(f"Unsupported model '{model_name}'.")
