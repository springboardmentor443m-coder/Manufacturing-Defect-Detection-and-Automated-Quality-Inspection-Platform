"""VisionInspect AI - Unified PatchCore Inspection Service.

Provides a production-ready, single-call inspection interface (`inspect(image, category)`)
integrating:
1. Category validation and routing across approved categories (bottle, metal_nut, tile).
2. Shared frozen ImageNet-pretrained ResNet18 feature extractor (no duplicate backbone loading
   and zero silent fallback to random weights).
3. Image preprocessing via ImagePreprocessor.
4. Category-isolated PatchCoreModel prediction (image anomaly score and 2D heatmap).
5. Integrity-verified calibrated threshold evaluation via PatchCoreDecisionPolicy
   (including runtime SHA-256 verification against loaded model artifacts).
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from src.preprocessing.preprocessor import ImagePreprocessor

from .calibration import (
    CalibrationResult,
    CategoryThreshold,
    InvalidCalibrationDataError,
    InvalidThresholdError,
    PatchCoreDecisionPolicy,
)
from .feature_extractor import (
    InvalidInputTensorError,
    PatchCoreError,
    PatchCoreFeatureExtractor,
    PretrainedWeightsUnavailableError,
)
from .memory_bank import CategoryMismatchError
from .model import (
    APPROVED_CATEGORIES,
    InvalidCategoryError,
    ModelNotFittedError,
    PatchCoreModel,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Service Exceptions
# ---------------------------------------------------------------------------

class InspectionServiceError(PatchCoreError):
    """Base exception for PatchCoreInspectionService errors."""


class ServiceNotReadyError(InspectionServiceError):
    """Raised when inspection is attempted before the service passes readiness checks."""


class ArtifactIntegrityError(InspectionServiceError):
    """Raised when model or calibration artifacts fail SHA-256 or integrity verification."""


# ---------------------------------------------------------------------------
# Structured Output Container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PatchCoreInspectionResult:
    """Structured single-image inspection outcome from PatchCoreInspectionService.

    Note: `is_anomaly` is an objective statistical anomaly flag (`anomaly_score > threshold`),
    not an industrial quality acceptance disposition (e.g., PASS/REVIEW/REJECT).
    """

    category: str
    anomaly_score: float
    threshold: float
    is_anomaly: bool
    confidence_margin: float
    heatmap: torch.Tensor
    model_artifact_sha256: str
    decision_policy: str
    caveat: str
    statistical_limitations: str = ""
    original_image_size: Optional[Tuple[int, int]] = None
    calibration_protocol: str = "Protocol A"
    nominal_fpr_target: float = 0.01
    quantile_method: str = "linear"
    latency_ms: float = 0.0

    @property
    def statistical_caveat(self) -> str:
        """Alias for the statistical decision caveat disclaimer."""
        return self.caveat

    @property
    def heatmap_numpy(self) -> np.ndarray:
        """Returns a defensive NumPy copy of the 2D continuous anomaly heatmap (H, W)."""
        return self.heatmap.detach().cpu().numpy().copy()

    def to_dict(self, include_heatmap: bool = False) -> Dict[str, Any]:
        """Serializes inspection result into a JSON-compatible dictionary."""
        payload = {
            "category": self.category,
            "anomaly_score": self.anomaly_score,
            "threshold": self.threshold,
            "is_anomaly": self.is_anomaly,
            "confidence_margin": self.confidence_margin,
            "model_artifact_sha256": self.model_artifact_sha256,
            "decision_policy": self.decision_policy,
            "caveat": self.caveat,
            "statistical_limitations": self.statistical_limitations,
            "original_image_size": list(self.original_image_size) if self.original_image_size else None,
            "calibration_protocol": self.calibration_protocol,
            "nominal_fpr_target": self.nominal_fpr_target,
            "quantile_method": self.quantile_method,
            "latency_ms": self.latency_ms,
            "heatmap_shape": list(self.heatmap.shape),
            "heatmap_min": float(self.heatmap.min().item()),
            "heatmap_max": float(self.heatmap.max().item()),
        }
        if include_heatmap:
            payload["heatmap"] = self.heatmap.detach().cpu().tolist()
        return payload


# ---------------------------------------------------------------------------
# Unified Inspection Service
# ---------------------------------------------------------------------------

def _compute_file_sha256(path: Union[str, Path]) -> str:
    """Computes lowercase hex SHA-256 checksum for a file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Artifact file not found for checksum calculation: {p}")
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class PatchCoreInspectionService:
    """Unified, integrity-enforced inspection service for all approved PatchCore categories."""

    DEFAULT_MODEL_PATHS: Dict[str, Path] = {
        cat: Path("artifacts/models/patchcore") / f"patchcore_{cat}.pt"
        for cat in APPROVED_CATEGORIES
    }
    DEFAULT_CALIBRATION_PATH: Path = Path("artifacts/models/patchcore/calibrated_thresholds.json")

    def __init__(
        self,
        models: Mapping[str, PatchCoreModel],
        calibration: Union[CalibrationResult, str, Path],
        model_checksums: Mapping[str, str],
        *,
        feature_extractor: Optional[PatchCoreFeatureExtractor] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
        allow_unpretrained_for_testing: bool = False,
    ) -> None:
        """Initializes and verifies the unified PatchCore inspection service.

        Args:
            models: Mapping covering all APPROVED_CATEGORIES to fitted PatchCoreModel instances.
            calibration: Loaded CalibrationResult or path to calibration JSON artifact.
            model_checksums: Mapping of category to actual SHA-256 hex digest of loaded model artifacts.
            feature_extractor: Optional shared feature extractor reference.
            preprocessor: Optional ImagePreprocessor instance.
            allow_unpretrained_for_testing: Must remain False in production; when False,
                strictly rejects any unpretrained (random-weight) feature extractor.

        Raises:
            InvalidCategoryError: If categories are invalid or missing.
            ModelNotFittedError: If any category model is unfitted.
            PretrainedWeightsUnavailableError: If pretrained weights are not active.
            ArtifactIntegrityError: If checksums are missing or mismatch calibration metadata.
            InvalidCalibrationDataError / InvalidThresholdError: If calibration fails validation.
        """
        self._ready: bool = False
        self._allow_unpretrained_for_testing = bool(allow_unpretrained_for_testing)

        # 1. Load & validate calibration artifact
        if isinstance(calibration, (str, Path)):
            calib_result = CalibrationResult.load_json(calibration, require_all_approved=True)
        elif isinstance(calibration, CalibrationResult):
            calib_result = calibration
        else:
            raise TypeError(
                f"calibration must be CalibrationResult or file path, got {type(calibration).__name__}"
            )

        if calib_result.dataset_split.strip().lower() == "test":
            raise InvalidCalibrationDataError(
                "Protocol violation: calibration dataset_split cannot be 'test'."
            )

        # Normalize & validate model registry completeness
        if not isinstance(models, Mapping) or not models:
            raise ServiceNotReadyError("models mapping must be a non-empty mapping covering all approved categories.")

        normalized_models: Dict[str, PatchCoreModel] = {}
        for raw_cat, model in models.items():
            if not isinstance(raw_cat, str) or raw_cat.strip().lower() not in APPROVED_CATEGORIES:
                raise InvalidCategoryError(
                    f"Unsupported category '{raw_cat}' in models registry. Approved: {APPROVED_CATEGORIES}"
                )
            norm_cat = raw_cat.strip().lower()
            if not isinstance(model, PatchCoreModel):
                raise TypeError(f"Model for '{norm_cat}' must be PatchCoreModel, got {type(model).__name__}")
            if model.category != norm_cat:
                raise CategoryMismatchError(
                    f"Model key '{norm_cat}' mismatches model.category '{model.category}'"
                )
            if not model.is_fitted:
                raise ModelNotFittedError(
                    f"PatchCoreModel for category '{norm_cat}' is not fitted."
                )
            if model.memory_bank.category != norm_cat:
                raise CategoryMismatchError(
                    f"Memory bank category '{model.memory_bank.category}' mismatches '{norm_cat}'"
                )
            normalized_models[norm_cat] = model

        missing_model_cats = [c for c in APPROVED_CATEGORIES if c not in normalized_models]
        if missing_model_cats:
            raise ServiceNotReadyError(
                f"Inspection service requires all approved categories {APPROVED_CATEGORIES}; "
                f"missing models for: {missing_model_cats}"
            )

        # 2. Validate checksums and calibration completeness
        if not isinstance(model_checksums, Mapping):
            raise TypeError(f"model_checksums must be a mapping, got {type(model_checksums).__name__}")

        normalized_checksums: Dict[str, str] = {}
        for raw_cat, sha in model_checksums.items():
            if not isinstance(raw_cat, str) or raw_cat.strip().lower() not in APPROVED_CATEGORIES:
                raise InvalidCategoryError(
                    f"Unsupported category '{raw_cat}' in model_checksums. Approved: {APPROVED_CATEGORIES}"
                )
            norm_cat = raw_cat.strip().lower()
            if not isinstance(sha, str) or not sha.strip():
                raise ArtifactIntegrityError(f"Missing or invalid SHA-256 checksum for model '{norm_cat}'.")
            normalized_checksums[norm_cat] = sha.strip().lower()

        missing_sha_cats = [c for c in APPROVED_CATEGORIES if c not in normalized_checksums]
        if missing_sha_cats:
            raise ArtifactIntegrityError(
                f"Missing actual model SHA-256 checksums for categories: {missing_sha_cats}"
            )

        missing_calib_cats = [c for c in APPROVED_CATEGORIES if c not in calib_result.category_thresholds]
        if missing_calib_cats:
            raise InvalidCalibrationDataError(
                f"Calibration artifact is missing thresholds for approved categories: {missing_calib_cats}"
            )

        # Build decision policy (validates non-empty, finite thresholds, approved categories)
        self._policy = PatchCoreDecisionPolicy(calib_result)

        # Enforce exact model SHA-256 binding against calibration thresholds
        for cat in APPROVED_CATEGORIES:
            cat_thresh = calib_result.category_thresholds[cat]
            expected_sha = cat_thresh.model_artifact_sha256
            actual_sha = normalized_checksums[cat]
            if not expected_sha or not isinstance(expected_sha, str):
                raise ArtifactIntegrityError(
                    f"Calibration threshold for '{cat}' is missing required 'model_artifact_sha256' provenance."
                )
            if expected_sha.strip().lower() != actual_sha:
                raise ArtifactIntegrityError(
                    f"Calibration/model SHA-256 mismatch for '{cat}'! "
                    f"Calibration expects '{expected_sha.strip().lower()}', "
                    f"but loaded model artifact has '{actual_sha}'."
                )

        # 3. Validate feature extractor & freeze invariants
        ref_extractor = feature_extractor or normalized_models[APPROVED_CATEGORIES[0]].feature_extractor
        for cat, model in normalized_models.items():
            ext = model.feature_extractor
            if not self._allow_unpretrained_for_testing and not ext.is_pretrained:
                raise PretrainedWeightsUnavailableError(
                    f"Model for category '{cat}' is using unpretrained ResNet18 weights "
                    f"(status={ext.weight_status.value}). Silent random-weight fallback is prohibited."
                )
            if ext.training:
                raise ArtifactIntegrityError(f"Feature extractor for '{cat}' must remain in eval() mode.")
            if any(p.requires_grad for p in ext.parameters()):
                raise ArtifactIntegrityError(f"Feature extractor for '{cat}' contains unfrozen parameters.")

        self._models: Dict[str, PatchCoreModel] = normalized_models
        self._calibration: CalibrationResult = calib_result
        self._model_checksums: Dict[str, str] = normalized_checksums
        self._feature_extractor: PatchCoreFeatureExtractor = ref_extractor
        self._preprocessor: ImagePreprocessor = preprocessor or ImagePreprocessor()
        self._ready = True

        # Run full integrity check
        self.verify_integrity()
        logger.info(
            "PatchCoreInspectionService ready for categories %s (shared_extractor=%s, pretrained=%s)",
            APPROVED_CATEGORIES,
            len({id(m.feature_extractor) for m in self._models.values()}) == 1,
            self._feature_extractor.is_pretrained,
        )

    @classmethod
    def from_artifacts(
        cls,
        model_paths: Optional[Mapping[str, Union[str, Path]]] = None,
        calibration_path: Union[str, Path] = DEFAULT_CALIBRATION_PATH,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
    ) -> PatchCoreInspectionService:
        """Loads shared pretrained backbone, all 3 category models, and calibrated thresholds from disk.

        Verifies file presence, secure deserialization, category isolation, pretrained weights,
        and exact SHA-256 alignment between model artifacts and calibration thresholds.
        """
        resolved_model_paths: Dict[str, Path] = {}
        src_paths = model_paths if model_paths is not None else cls.DEFAULT_MODEL_PATHS

        for raw_cat, raw_path in src_paths.items():
            if not isinstance(raw_cat, str) or raw_cat.strip().lower() not in APPROVED_CATEGORIES:
                raise InvalidCategoryError(
                    f"Unsupported category '{raw_cat}' in model_paths. Approved: {APPROVED_CATEGORIES}"
                )
            norm_cat = raw_cat.strip().lower()
            p = Path(raw_path)
            if not p.is_file():
                raise FileNotFoundError(f"PatchCore model artifact missing for '{norm_cat}': {p}")
            resolved_model_paths[norm_cat] = p

        missing_cats = [c for c in APPROVED_CATEGORIES if c not in resolved_model_paths]
        if missing_cats:
            raise ServiceNotReadyError(
                f"Cannot start PatchCoreInspectionService: missing model_paths for {missing_cats}"
            )

        calib_p = Path(calibration_path)
        if not calib_p.is_file():
            raise FileNotFoundError(f"Calibration artifact missing at: {calib_p}")

        # Load and validate calibration first (fail fast before heavy model loading)
        calib_result = CalibrationResult.load_json(calib_p, require_all_approved=True)

        # Compute actual SHA-256 checksums for all model artifacts
        model_checksums = {
            cat: _compute_file_sha256(path)
            for cat, path in resolved_model_paths.items()
        }

        # Initialize ONE shared frozen pretrained feature extractor across all 3 models
        target_device = torch.device(device) if device is not None else torch.device("cpu")
        shared_extractor = PatchCoreFeatureExtractor(
            pretrained=True,
            checkpoint_path=checkpoint_path,
            device=target_device,
        )

        # Load category-specific models sharing the single backbone
        models: Dict[str, PatchCoreModel] = {}
        for cat in APPROVED_CATEGORIES:
            models[cat] = PatchCoreModel.load(
                path=resolved_model_paths[cat],
                category=cat,
                feature_extractor=shared_extractor,
                device=target_device,
            )

        return cls(
            models=models,
            calibration=calib_result,
            model_checksums=model_checksums,
            feature_extractor=shared_extractor,
            preprocessor=preprocessor,
            allow_unpretrained_for_testing=False,
        )

    @property
    def is_ready(self) -> bool:
        """Returns True if all categories, weights, and calibration checks passed."""
        return self._ready

    @property
    def categories(self) -> Tuple[str, ...]:
        """Returns supported approved product categories."""
        return APPROVED_CATEGORIES

    @property
    def feature_extractor(self) -> PatchCoreFeatureExtractor:
        """Returns the shared feature extractor."""
        return self._feature_extractor

    @property
    def decision_policy(self) -> PatchCoreDecisionPolicy:
        """Returns the calibrated decision policy."""
        return self._policy

    @property
    def calibration(self) -> CalibrationResult:
        """Returns the loaded CalibrationResult."""
        return self._calibration

    @property
    def model_checksums(self) -> Dict[str, str]:
        """Returns a defensive copy of verified model SHA-256 checksums."""
        return dict(self._model_checksums)

    def get_model(self, category: str) -> PatchCoreModel:
        """Returns the category-specific PatchCoreModel after validating category."""
        norm_cat = self._validate_category(category)
        return self._models[norm_cat]

    def _validate_category(self, category: str) -> str:
        """Validates and normalizes a category name against APPROVED_CATEGORIES."""
        if not isinstance(category, str) or not category.strip():
            raise InvalidCategoryError(
                f"Category must be a non-empty string in {APPROVED_CATEGORIES}, got {category!r}"
            )
        norm_cat = category.strip().lower()
        if norm_cat not in APPROVED_CATEGORIES:
            raise InvalidCategoryError(
                f"Unknown category '{category}'. Approved categories are: {APPROVED_CATEGORIES}"
            )
        if norm_cat not in self._models:
            raise ServiceNotReadyError(f"Model for category '{norm_cat}' is not loaded.")
        return norm_cat

    def verify_integrity(self) -> bool:
        """Verifies service readiness, frozen weights, finite thresholds, and SHA-256 bindings."""
        for cat in APPROVED_CATEGORIES:
            model = self._models.get(cat)
            if model is None or not model.is_fitted or model.category != cat or model.memory_bank.category != cat:
                raise ServiceNotReadyError(f"Model integrity check failed for category '{cat}'.")

            ext = model.feature_extractor
            if not self._allow_unpretrained_for_testing and not ext.is_pretrained:
                raise PretrainedWeightsUnavailableError(
                    f"Pretrained weights missing for '{cat}' feature extractor."
                )
            if ext.training or any(p.requires_grad for p in ext.parameters()):
                raise ArtifactIntegrityError(
                    f"Feature extractor for '{cat}' must be frozen and in eval() mode."
                )

            thresh_obj = self._calibration.category_thresholds.get(cat)
            if thresh_obj is None or not math.isfinite(thresh_obj.threshold):
                raise InvalidThresholdError(f"Calibration threshold missing or non-finite for '{cat}'.")

            actual_sha = self._model_checksums.get(cat, "")
            expected_sha = (thresh_obj.model_artifact_sha256 or "").strip().lower()
            if not actual_sha or actual_sha != expected_sha:
                raise ArtifactIntegrityError(
                    f"SHA-256 checksum mismatch for '{cat}': model='{actual_sha}', calibration='{expected_sha}'."
                )
        return True

    def get_status(self) -> Dict[str, Any]:
        """Returns an operational readiness summary without exposing mutable internal tensors."""
        return {
            "is_ready": self._ready,
            "categories": list(APPROVED_CATEGORIES),
            "shared_feature_extractor": len({id(m.feature_extractor) for m in self._models.values()}) == 1,
            "weight_status": self._feature_extractor.weight_status.value,
            "is_pretrained": self._feature_extractor.is_pretrained,
            "calibration_protocol": self._calibration.protocol,
            "calibration_split": self._calibration.dataset_split,
            "nominal_fpr_target": self._calibration.config.nominal_fpr_target,
            "quantile_method": self._calibration.config.quantile_method,
            "models": {
                cat: {
                    "is_fitted": self._models[cat].is_fitted,
                    "memory_bank_patches": len(self._models[cat].memory_bank),
                    "threshold": self._policy.thresholds[cat],
                    "model_artifact_sha256": self._model_checksums[cat],
                }
                for cat in APPROVED_CATEGORIES
            },
        }

    @torch.no_grad()
    def inspect(
        self,
        image: Union[Path, str, bytes, Image.Image, torch.Tensor],
        category: str,
    ) -> PatchCoreInspectionResult:
        """Executes single-call end-to-end PatchCore defect inspection on one image.

        Args:
            image: Input image as Path, path str, encoded bytes, PIL.Image, or
                preprocessed single-image tensor of shape (3, 256, 256) or (1, 3, 256, 256).
            category: Approved product category ('bottle', 'metal_nut', 'tile').

        Returns:
            PatchCoreInspectionResult containing score, threshold, anomaly flag,
            confidence margin, 2D heatmap, model SHA-256, policy metadata, and caveat.
        """
        if not self._ready:
            raise ServiceNotReadyError("PatchCoreInspectionService is not ready.")

        t_start = time.perf_counter()
        norm_cat = self._validate_category(category)
        model = self._models[norm_cat]

        original_size: Optional[Tuple[int, int]] = None
        if isinstance(image, torch.Tensor):
            tensor = image
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)
            elif tensor.dim() != 4:
                raise InvalidInputTensorError(
                    f"Expected 3D (3, H, W) or 4D (1, 3, H, W) image tensor, got {tensor.dim()}D {tuple(tensor.shape)}"
                )
            if tensor.shape[0] != 1:
                raise InvalidInputTensorError(
                    f"inspect() processes one image at a time (batch_size=1), got batch_size={tensor.shape[0]}"
                )
            original_size = (int(tensor.shape[3]), int(tensor.shape[2]))
        else:
            prep = self._preprocessor.preprocess(image)
            tensor = prep.tensor.unsqueeze(0)
            original_size = prep.original_size

        tensor_dev = tensor.to(model.device)
        prediction = model.predict(tensor_dev)

        score = prediction.image_score
        decision = self._policy.evaluate(norm_cat, score)
        cat_thresh: CategoryThreshold = self._calibration.category_thresholds[norm_cat]

        # Defensive clone on CPU float32 (H, W) so caller mutation cannot touch internal state
        heatmap_2d = prediction.anomaly_map.squeeze(0).squeeze(0).detach().cpu().to(torch.float32).clone()

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        return PatchCoreInspectionResult(
            category=norm_cat,
            anomaly_score=decision.anomaly_score,
            threshold=decision.threshold,
            is_anomaly=decision.is_anomaly,
            confidence_margin=decision.confidence_margin,
            heatmap=heatmap_2d,
            model_artifact_sha256=self._model_checksums[norm_cat],
            decision_policy=decision.decision_policy,
            caveat=decision.caveat,
            statistical_limitations=cat_thresh.statistical_limitations,
            original_image_size=original_size,
            calibration_protocol=self._calibration.protocol,
            nominal_fpr_target=cat_thresh.nominal_fpr_target,
            quantile_method=cat_thresh.quantile_method,
            latency_ms=elapsed_ms,
        )
