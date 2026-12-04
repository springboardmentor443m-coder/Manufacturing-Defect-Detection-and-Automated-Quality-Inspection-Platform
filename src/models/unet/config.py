"""VisionInspect AI - Configuration and Exceptions for Supervised U-Net Segmentation.

Defines category constraints, authorized ResNet18 checkpoint governance constants,
exception hierarchy, and immutable dataclasses for model, loss, training, and evaluation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

APPROVED_CATEGORIES: Tuple[str, ...] = ("bottle", "metal_nut", "tile")

RESNET18_CHECKPOINT_NAME: str = "resnet18-f37072fd.pth"
RESNET18_CHECKPOINT_SHA256: str = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
UNET_CHECKPOINT_SCHEMA_VERSION: str = "1.0.0"
DEFAULT_UNET_REPORTS_DIR: Path = Path("artifacts/reports/unet")


class WeightStatus(str, Enum):
    """Governance status of U-Net encoder backbone and checkpoint weights."""

    PRETRAINED_CACHED = "pretrained_cached"
    PRETRAINED_OFFLINE = "pretrained_offline"
    CHECKPOINT_LOADED = "checkpoint_loaded"
    STRUCTURAL_UNINITIALIZED = "structural_uninitialized"
    BLOCKED_MISSING_WEIGHTS = "blocked_missing_weights"


# ---------------------------------------------------------------------------
# Exception Hierarchy
# ---------------------------------------------------------------------------

class UNetError(Exception):
    """Base exception for supervised U-Net segmentation errors."""


class InvalidCategoryError(UNetError):
    """Raised when an unapproved or empty category is specified."""


class CategoryMismatchError(UNetError):
    """Raised when dataset records, models, or checkpoints violate category isolation."""


class UNetWeightsUnavailableError(UNetError):
    """Raised when required pretrained ResNet18 weights are missing, corrupted, or fail SHA-256."""


class InvalidInputTensorError(UNetError):
    """Raised when an input image or mask tensor fails rank, channel, shape, dtype, or finite checks."""


class ManifestValidationError(UNetError):
    """Raised when a Protocol B manifest fails schema, path, duplicate, or category checks."""


class InvalidCheckpointError(UNetError):
    """Raised when a U-Net checkpoint fails deserialization, schema, or compatibility verification."""


class TrainingNumericalError(UNetError):
    """Raised when NaN or Inf loss/logits occur during training or validation."""


class InvalidMetricInputError(UNetError):
    """Raised when metric computation receives malformed predictions or targets."""


class CalibratedThresholdError(UNetError, ValueError):
    """Raised when calibrated U-Net validation thresholds are missing, malformed, or inconsistent."""


# ---------------------------------------------------------------------------
# Validation Helpers
# ---------------------------------------------------------------------------

def validate_category(category: str) -> str:
    """Validates and normalizes a product category against APPROVED_CATEGORIES."""
    if not isinstance(category, str) or not category.strip():
        raise InvalidCategoryError(
            f"Category must be a non-empty string in {APPROVED_CATEGORIES}, got {category!r}"
        )
    norm_cat = category.strip().lower()
    if norm_cat not in APPROVED_CATEGORIES:
        raise InvalidCategoryError(
            f"Category '{category}' is not approved. Approved categories are: {APPROVED_CATEGORIES}"
        )
    return norm_cat


# ---------------------------------------------------------------------------
# Configuration Dataclasses
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NormalizationConfig:
    """ImageNet RGB channel normalization parameters."""

    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class UNetModelConfig:
    """Architecture and initialization specification for category-specific ResNet18UNet."""

    category: str
    encoder_name: str = "resnet18"
    pretrained: bool = True
    freeze_encoder: bool = False
    checkpoint_path: Optional[str] = None
    expected_checkpoint_sha256: str = RESNET18_CHECKPOINT_SHA256
    in_channels: int = 3
    out_classes: int = 1
    input_size: Tuple[int, int] = (256, 256)  # (width, height)
    decoder_channels: Tuple[int, ...] = (256, 128, 64, 64, 32)
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)

    def __post_init__(self) -> None:
        norm_cat = validate_category(self.category)
        object.__setattr__(self, "category", norm_cat)
        if self.in_channels != 3:
            raise ValueError(f"in_channels must be 3 for RGB ResNet18UNet, got {self.in_channels}")
        if self.out_classes != 1:
            raise ValueError(f"out_classes must be 1 for binary defect segmentation, got {self.out_classes}")
        if len(self.input_size) != 2 or self.input_size[0] < 32 or self.input_size[1] < 32:
            raise ValueError(f"input_size must be (W, H) >= 32, got {self.input_size}")
        if self.input_size[0] % 32 != 0 or self.input_size[1] % 32 != 0:
            raise ValueError(f"input_size dimensions must be divisible by 32, got {self.input_size}")
        if len(self.decoder_channels) != 5 or any(c <= 0 for c in self.decoder_channels):
            raise ValueError(f"decoder_channels must have 5 positive ints, got {self.decoder_channels}")

    def to_dict(self) -> Dict[str, Any]:
        """Serializes model configuration into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class LossConfig:
    """Composite segmentation loss configuration (BCEWithLogits + SoftDice)."""

    bce_weight: float = 0.5
    dice_weight: float = 0.5
    dice_smooth: float = 1.0

    def __post_init__(self) -> None:
        if self.bce_weight < 0.0 or self.dice_weight < 0.0:
            raise ValueError("Loss weights must be non-negative.")
        if (self.bce_weight + self.dice_weight) <= 0.0:
            raise ValueError("At least one of bce_weight or dice_weight must be strictly positive.")
        if self.dice_smooth <= 0.0:
            raise ValueError(f"dice_smooth must be strictly positive, got {self.dice_smooth}")


@dataclass(frozen=True)
class TrainingConfig:
    """Configurable initial baseline training hyperparameters (not tuned optima)."""

    category: str
    encoder_lr: float = 1e-4
    decoder_lr: float = 3e-4
    weight_decay: float = 1e-4
    max_epochs: int = 50
    early_stopping_patience: int = 12
    grad_clip_norm: Optional[float] = 1.0
    batch_size: int = 8
    num_workers: int = 0
    seed: int = 42
    scheduler_name: str = "cosine"   # "cosine", "plateau", "none"
    min_lr: float = 1e-6
    selection_metric: str = "micro_dice"
    default_threshold: float = 0.5
    save_optimizer_state: bool = False
    loss_config: LossConfig = field(default_factory=LossConfig)

    def __post_init__(self) -> None:
        norm_cat = validate_category(self.category)
        object.__setattr__(self, "category", norm_cat)
        if self.encoder_lr <= 0.0 or self.decoder_lr <= 0.0:
            raise ValueError("Learning rates must be strictly positive.")
        if self.weight_decay < 0.0:
            raise ValueError("weight_decay must be non-negative.")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be >= 1.")
        if self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be >= 1.")
        if self.grad_clip_norm is not None and self.grad_clip_norm <= 0.0:
            raise ValueError("grad_clip_norm must be positive or None.")
        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1.")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0.")
        if self.scheduler_name not in ("cosine", "plateau", "none"):
            raise ValueError(f"Unsupported scheduler_name '{self.scheduler_name}'")
        if self.selection_metric not in ("micro_dice", "micro_iou", "defect_mean_dice"):
            raise ValueError(f"Unsupported selection_metric '{self.selection_metric}'")
        if not (0.0 < self.default_threshold < 1.0):
            raise ValueError("default_threshold must lie strictly in (0.0, 1.0).")

    def to_dict(self) -> Dict[str, Any]:
        """Serializes training configuration into a JSON-compatible dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for validation threshold sweeps and split evaluation."""

    threshold_min: float = 0.10
    threshold_max: float = 0.90
    threshold_step: float = 0.05
    default_threshold: float = 0.50
    normal_fp_warning_threshold: float = 0.05

    def __post_init__(self) -> None:
        if not (0.0 < self.threshold_min < self.threshold_max < 1.0):
            raise ValueError("Threshold sweep bounds must satisfy 0 < min < max < 1.")
        if self.threshold_step <= 0.0:
            raise ValueError("threshold_step must be strictly positive.")
        if not (0.0 < self.default_threshold < 1.0):
            raise ValueError("default_threshold must lie in (0.0, 1.0).")
