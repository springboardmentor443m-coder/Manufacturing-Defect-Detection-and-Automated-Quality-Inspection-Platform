"""VisionInspect AI — Shared Inference Contracts, Input Validation & Exceptions.

Defines the common abstract runner interface (`BaseModelRunner`), structured immutable
outputs keeping PatchCore Euclidean k-NN distances and U-Net sigmoid probabilities
strictly separated, device resolution, and input preprocessing adapters.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from src.preprocessing.preprocessor import ImagePreprocessConfig, ImagePreprocessor

logger = logging.getLogger(__name__)

APPROVED_CATEGORIES: Tuple[str, ...] = ("bottle", "metal_nut", "tile")
SUPPORTED_IMAGE_INPUT_TYPES = (Path, str, bytes, Image.Image, torch.Tensor)


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------

class InferenceError(Exception):
    """Base exception for runtime inference and dispatching errors."""


class UnsupportedCategoryError(InferenceError, ValueError):
    """Raised when an unapproved or empty category is requested."""


class UnsupportedModelTypeError(InferenceError, ValueError):
    """Raised when an unknown model runner or dispatch mode is requested."""


class InvalidImageInputError(InferenceError, ValueError):
    """Raised when an uploaded image or tensor violates type, shape, or finiteness rules."""


class PreprocessingFailedError(InferenceError, ValueError):
    """Raised when image decoding, resizing, or normalization fails."""


class ModelInitializationError(InferenceError, RuntimeError):
    """Raised when device allocation, weight loading, or model initialization fails."""


class ArtifactVerificationError(InferenceError):
    """Raised when Phase 5A registry cryptographic verification fails."""


class ModelExecutionError(InferenceError, RuntimeError):
    """Raised when forward inference fails at runtime."""


class InvalidOutputShapeError(InferenceError, ValueError):
    """Raised when raw model outputs violate expected tensor ranks or shapes."""


class NonFiniteOutputError(InferenceError, ValueError):
    """Raised when model outputs contain NaN or Inf values."""


# ---------------------------------------------------------------------------
# Device & Input Helpers
# ---------------------------------------------------------------------------

def validate_approved_category(category: str) -> str:
    """Normalizes and validates a category name against APPROVED_CATEGORIES."""
    if not isinstance(category, str) or not category.strip():
        raise UnsupportedCategoryError(
            f"Category must be a non-empty string in {APPROVED_CATEGORIES}."
        )
    norm = category.strip().lower()
    if norm not in APPROVED_CATEGORIES:
        raise UnsupportedCategoryError(
            f"Unsupported category '{category}'. Approved categories are: {APPROVED_CATEGORIES}."
        )
    return norm


def resolve_inference_device(requested_device: str) -> torch.device:
    """Resolves runtime PyTorch device without ever falsely claiming CUDA on CPU hosts."""
    if not isinstance(requested_device, str) or not requested_device.strip():
        raise ModelInitializationError(
            f"Invalid requested ML device: {requested_device!r}"
        )
    norm = requested_device.strip().lower()
    if norm == "cpu":
        return torch.device("cpu")
    if norm == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if norm == "cuda" or norm.startswith("cuda:"):
        if not torch.cuda.is_available():
            raise ModelInitializationError(
                f"Requested device '{norm}' is unavailable because CUDA is not available on this host."
            )
        if norm.startswith("cuda:"):
            try:
                idx = int(norm.split(":", 1)[1])
            except ValueError as exc:
                raise ModelInitializationError(f"Invalid CUDA device index in '{norm}'.") from exc
            if idx < 0 or idx >= torch.cuda.device_count():
                raise ModelInitializationError(
                    f"Requested CUDA device '{norm}' exceeds available device count ({torch.cuda.device_count()})."
                )
        return torch.device(norm)
    raise ModelInitializationError(f"Unsupported ML device '{requested_device}'.")


@dataclass(frozen=True)
class PreparedInferenceInput:
    """Validated, preprocessed single-image input shared across runners."""

    tensor: torch.Tensor                  # (1, 3, H, W) float32 CPU tensor
    original_width: int
    original_height: int
    processed_width: int
    processed_height: int
    original_rgb: Optional[np.ndarray] = None  # (H_orig, W_orig, 3) uint8 RGB when decoded from image bytes/file/PIL


def prepare_inference_input(
    image: Union[Path, str, bytes, Image.Image, torch.Tensor, PreparedInferenceInput],
    preprocessor: Optional[ImagePreprocessor] = None,
    *,
    expected_size: Tuple[int, int] = (256, 256),
) -> PreparedInferenceInput:
    """Validates and prepares a single image once without double preprocessing."""
    if isinstance(image, PreparedInferenceInput):
        return image

    target_w, target_h = expected_size
    if isinstance(image, torch.Tensor):
        if image.dtype not in (torch.float32, torch.float16, torch.bfloat16, torch.float64):
            raise InvalidImageInputError(
                f"Input tensor must have floating-point dtype, got {image.dtype}."
            )
        t = image.detach().to(dtype=torch.float32, device="cpu")
        if t.dim() == 3:
            t = t.unsqueeze(0)
        elif t.dim() != 4:
            raise InvalidImageInputError(
                f"Expected 3D (3, H, W) or 4D (1, 3, H, W) tensor, got {t.dim()}D {tuple(t.shape)}."
            )
        if t.shape[0] != 1 or t.shape[1] != 3:
            raise InvalidImageInputError(
                f"Expected tensor batch shape (1, 3, {target_h}, {target_w}), got {tuple(t.shape)}."
            )
        if (t.shape[3], t.shape[2]) != (target_w, target_h):
            raise InvalidImageInputError(
                f"Tensor spatial resolution {(t.shape[3], t.shape[2])} does not match expected {(target_w, target_h)}."
            )
        if not bool(torch.isfinite(t).all().item()):
            raise InvalidImageInputError("Input tensor contains NaN or Inf values.")
        return PreparedInferenceInput(
            tensor=t.contiguous(),
            original_width=int(target_w),
            original_height=int(target_h),
            processed_width=int(target_w),
            processed_height=int(target_h),
            original_rgb=None,
        )

    if not isinstance(image, (Path, str, bytes, Image.Image)):
        raise InvalidImageInputError(
            f"Unsupported image input type: {type(image).__name__}. "
            "Supported inputs: Path, str, bytes, PIL.Image.Image, or preprocessed Tensor."
        )

    prep = preprocessor or ImagePreprocessor(ImagePreprocessConfig(target_size=expected_size))
    try:
        raw_img = prep.load_and_validate(image)
        orig_w, orig_h = raw_img.size
        rgb_img = prep.convert_to_rgb(raw_img)
        original_rgb = np.asarray(rgb_img, dtype=np.uint8).copy()
        resized_img = prep.resize(rgb_img, target_size=expected_size)
        tensor = prep.normalize_to_tensor(resized_img)
    except Exception as exc:
        if isinstance(exc, (InvalidImageInputError, PreprocessingFailedError)):
            raise
        raise PreprocessingFailedError(
            f"Image decoding or preprocessing failed: {exc}"
        ) from exc

    tensor_4d = tensor.unsqueeze(0).contiguous()
    if not bool(torch.isfinite(tensor_4d).all().item()):
        raise PreprocessingFailedError("Preprocessed input tensor contains non-finite values.")

    return PreparedInferenceInput(
        tensor=tensor_4d,
        original_width=int(orig_w),
        original_height=int(orig_h),
        processed_width=int(target_w),
        processed_height=int(target_h),
        original_rgb=original_rgb,
    )


# ---------------------------------------------------------------------------
# Immutable Model-Specific & Common Result Containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PatchCoreRawOutput:
    """Raw PatchCore anomaly outputs in Euclidean k-NN distance space (NOT probability)."""

    category: str
    protocol: str
    score_space: str
    anomaly_score: float
    calibrated_threshold: float
    is_anomaly: bool
    confidence_margin: float
    anomaly_map: np.ndarray              # (256, 256) float32 CPU numpy array
    calibration_protocol: str
    artifact_sha256: str


@dataclass(frozen=True)
class UNetRawOutput:
    """Raw U-Net segmentation outputs in sigmoid pixel probability space."""

    category: str
    score_space: str
    probability_map: np.ndarray          # (256, 256) float32 in [0.0, 1.0]
    binary_mask: np.ndarray              # (256, 256) uint8 strictly in {0, 1}
    calibrated_threshold: float
    threshold_source: str
    predicted_defect_pixels: int
    predicted_defect_area_pct: float
    max_probability: float
    mean_probability: float
    checkpoint_sha256: str


@dataclass(frozen=True)
class RunnerPrediction:
    """Common single-model runner output preserving model-specific score semantics."""

    category: str
    model_type: str
    artifact_sha256: str
    protocol: Optional[str]
    inference_duration_ms: float
    input_width: int
    input_height: int
    processed_width: int
    processed_height: int
    device: str
    success: bool
    patchcore_output: Optional[PatchCoreRawOutput] = None
    unet_output: Optional[UNetRawOutput] = None


# ---------------------------------------------------------------------------
# Abstract Base Runner
# ---------------------------------------------------------------------------

class BaseModelRunner(ABC):
    """Abstract runtime contract for category-isolated inference runners."""

    @property
    @abstractmethod
    def model_type(self) -> str:
        """Identifier of the underlying model family (e.g. 'patchcore', 'unet')."""

    @property
    def supported_categories(self) -> Tuple[str, ...]:
        """Approved product categories supported by this runner."""
        return APPROVED_CATEGORIES

    @property
    @abstractmethod
    def device(self) -> torch.device:
        """Resolved execution PyTorch device."""

    @abstractmethod
    def is_loaded(self, category: str) -> bool:
        """Returns True if the category-specific model is loaded in memory."""

    @abstractmethod
    def load(self, category: str) -> None:
        """Verifies integrity and initializes the category model in memory."""

    @abstractmethod
    def unload(self, category: Optional[str] = None) -> None:
        """Releases cached model weights for one or all categories."""

    @abstractmethod
    def predict(
        self,
        image: Union[Path, str, bytes, Image.Image, torch.Tensor, PreparedInferenceInput],
        category: str,
    ) -> RunnerPrediction:
        """Executes deterministic evaluation-mode inference for one image."""
