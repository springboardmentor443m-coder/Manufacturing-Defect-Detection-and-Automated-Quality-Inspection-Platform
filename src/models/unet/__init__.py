"""VisionInspect AI - Supervised U-Net Defect Segmentation Package.

Provides independent category-specific ResNet18-Encoder U-Net models and pipelines
for supervised pixel-level defect segmentation across approved categories:
- bottle
- metal_nut
- tile
"""

from .architecture import ConvBlock, DecoderBlock, ResNet18UNet
from .config import (
    APPROVED_CATEGORIES,
    DEFAULT_UNET_REPORTS_DIR,
    RESNET18_CHECKPOINT_NAME,
    RESNET18_CHECKPOINT_SHA256,
    UNET_CHECKPOINT_SCHEMA_VERSION,
    CalibratedThresholdError,
    CategoryMismatchError,
    EvaluationConfig,
    InvalidCategoryError,
    InvalidCheckpointError,
    InvalidInputTensorError,
    InvalidMetricInputError,
    LossConfig,
    ManifestValidationError,
    NormalizationConfig,
    TrainingConfig,
    TrainingNumericalError,
    UNetError,
    UNetModelConfig,
    UNetWeightsUnavailableError,
    WeightStatus,
    validate_category,
)
from .dataset import (
    EXPECTED_PROTOCOL_B_NAME,
    ManifestLoadResult,
    UNetCategoryDataModule,
    UNetCategoryDataset,
    create_category_dataloader,
    load_protocol_b_manifest,
    verify_splits_disjoint,
)
from .evaluation import (
    CalibratedThresholdResult,
    ThresholdCandidateResult,
    ThresholdSweepResult,
    UNetEvaluationReport,
    UNetEvaluator,
    load_calibrated_threshold,
)
from .inference import UNetPredictionResult, UNetSegmentor
from .losses import BCEWithDiceLoss, LossOutput, SoftDiceLoss
from .metrics import SegmentationMetricsResult, SegmentationMetricTracker
from .trainer import (
    EpochHistoryEntry,
    LoadedUNetCheckpoint,
    TrainingResult,
    UNetTrainer,
    compute_checkpoint_sha256,
    load_unet_checkpoint,
    save_unet_checkpoint,
    set_reproducible_seed,
)

__all__ = [
    # Config & Exceptions
    "APPROVED_CATEGORIES",
    "DEFAULT_UNET_REPORTS_DIR",
    "RESNET18_CHECKPOINT_NAME",
    "RESNET18_CHECKPOINT_SHA256",
    "UNET_CHECKPOINT_SCHEMA_VERSION",
    "WeightStatus",
    "UNetError",
    "CalibratedThresholdError",
    "InvalidCategoryError",
    "CategoryMismatchError",
    "UNetWeightsUnavailableError",
    "InvalidInputTensorError",
    "ManifestValidationError",
    "InvalidCheckpointError",
    "TrainingNumericalError",
    "InvalidMetricInputError",
    "validate_category",
    "NormalizationConfig",
    "UNetModelConfig",
    "LossConfig",
    "TrainingConfig",
    "EvaluationConfig",
    # Architecture
    "ConvBlock",
    "DecoderBlock",
    "ResNet18UNet",
    # Dataset & Manifests
    "EXPECTED_PROTOCOL_B_NAME",
    "ManifestLoadResult",
    "load_protocol_b_manifest",
    "verify_splits_disjoint",
    "UNetCategoryDataset",
    "create_category_dataloader",
    "UNetCategoryDataModule",
    # Losses & Metrics
    "LossOutput",
    "SoftDiceLoss",
    "BCEWithDiceLoss",
    "SegmentationMetricsResult",
    "SegmentationMetricTracker",
    # Trainer & Checkpointing
    "set_reproducible_seed",
    "compute_checkpoint_sha256",
    "save_unet_checkpoint",
    "load_unet_checkpoint",
    "LoadedUNetCheckpoint",
    "EpochHistoryEntry",
    "TrainingResult",
    "UNetTrainer",
    # Evaluation & Inference
    "CalibratedThresholdResult",
    "load_calibrated_threshold",
    "ThresholdCandidateResult",
    "ThresholdSweepResult",
    "UNetEvaluationReport",
    "UNetEvaluator",
    "UNetPredictionResult",
    "UNetSegmentor",
]
