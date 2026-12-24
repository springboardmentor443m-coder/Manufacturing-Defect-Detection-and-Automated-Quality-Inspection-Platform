"""VisionInspect AI - PatchCore Architecture Package.

Provides modular, category-isolated unsupervised anomaly detection components:
- PatchCoreFeatureExtractor: Multi-scale intermediate feature extractor with strict weight governance.
- PatchMemoryBank: Category-isolated nominal patch storage with metadata validation.
- GreedyKCenterSampler: Reproducible minimax facility location coreset subsampling.
- PatchCoreScorer: Nearest-neighbor patch distance anomaly scorer, heatmap generator, and image-level scorer.
- PatchCoreModel: High-level unified orchestrator for fitting, inference, evaluation, and safe serialization.
"""

from .calibration import (
    CalibrationConfig,
    CalibrationError,
    CalibrationResult,
    CategoryThreshold,
    InspectionDecision,
    InvalidCalibrationDataError,
    InvalidThresholdError,
    PatchCoreDecisionPolicy,
    PatchCoreThresholdCalibrator,
)
from .coreset import (
    BaseCoresetSampler,
    CoresetError,
    CoresetResult,
    GreedyKCenterSampler,
    InvalidFeatureMatrixError,
    InvalidSamplingParameterError,
)
from .evaluation import (
    AggregateEvaluationReport,
    CategoryEvaluationResult,
    EvaluationError,
    InvalidEvaluationDataError,
    MetricComputationError,
    PatchCoreEvaluator,
    compute_aupro,
    compute_image_auroc,
    compute_pixel_ap,
    compute_pixel_auroc,
)
from .feature_extractor import (
    FeatureExtractionOutput,
    InvalidInputTensorError,
    PatchCoreError,
    PatchCoreFeatureExtractor,
    PretrainedWeightsUnavailableError,
    WeightStatus,
)
from .inspection_service import (
    ArtifactIntegrityError,
    InspectionServiceError,
    PatchCoreInspectionResult,
    PatchCoreInspectionService,
    ServiceNotReadyError,
)
from .memory_bank import (
    CategoryMismatchError,
    EmptyMemoryBankError,
    InvalidMemoryBankDataError,
    InvalidMemoryBankFileError,
    MemoryBankError,
    MemoryBankMetadata,
    PatchMemoryBank,
)
from .model import (
    APPROVED_CATEGORIES,
    EmptyTrainingDataError,
    InvalidCategoryError,
    InvalidModelArtifactError,
    InvalidTrainingDataError,
    ModelNotFittedError,
    PatchCoreEvaluationResult,
    PatchCoreModel,
    PatchCoreModelError,
    PatchCorePrediction,
)
from .scorer import (
    AnomalyScoreResult,
    PatchCoreScorer,
    PatchCoreScorerError,
    ScorerDimensionMismatchError,
    ScorerInvalidInputError,
)

__all__ = [
    # Feature Extractor
    "PatchCoreFeatureExtractor",
    "FeatureExtractionOutput",
    "WeightStatus",
    "PatchCoreError",
    "PretrainedWeightsUnavailableError",
    "InvalidInputTensorError",
    # Memory Bank
    "PatchMemoryBank",
    "MemoryBankMetadata",
    "MemoryBankError",
    "CategoryMismatchError",
    "EmptyMemoryBankError",
    "InvalidMemoryBankDataError",
    "InvalidMemoryBankFileError",
    # Coreset Sampler
    "BaseCoresetSampler",
    "GreedyKCenterSampler",
    "CoresetResult",
    "CoresetError",
    "InvalidSamplingParameterError",
    "InvalidFeatureMatrixError",
    # Anomaly Scorer
    "PatchCoreScorer",
    "AnomalyScoreResult",
    "PatchCoreScorerError",
    "ScorerDimensionMismatchError",
    "ScorerInvalidInputError",
    # Unified Model Orchestrator
    "PatchCoreModel",
    "PatchCorePrediction",
    "PatchCoreEvaluationResult",
    "PatchCoreModelError",
    "InvalidCategoryError",
    "ModelNotFittedError",
    "EmptyTrainingDataError",
    "InvalidTrainingDataError",
    "InvalidModelArtifactError",
    "APPROVED_CATEGORIES",
    # Evaluation Pipeline & Metrics
    "PatchCoreEvaluator",
    "compute_image_auroc",
    "compute_pixel_auroc",
    "compute_pixel_ap",
    "compute_aupro",
    "CategoryEvaluationResult",
    "AggregateEvaluationReport",
    "EvaluationError",
    "InvalidEvaluationDataError",
    "MetricComputationError",
    # Calibration & Decision Policy
    "CalibrationConfig",
    "CategoryThreshold",
    "InspectionDecision",
    "CalibrationResult",
    "PatchCoreThresholdCalibrator",
    "PatchCoreDecisionPolicy",
    "CalibrationError",
    "InvalidCalibrationDataError",
    "InvalidThresholdError",
    # Unified Inspection Service
    "PatchCoreInspectionService",
    "PatchCoreInspectionResult",
    "InspectionServiceError",
    "ServiceNotReadyError",
    "ArtifactIntegrityError",
]
