"""VisionInspect AI - Unified PatchCoreModel Orchestrator Module.

Provides a production-grade, category-isolated high-level orchestrator that unifies:
- Feature Extraction: Multi-scale intermediate features via ResNet18 Layer2+Layer3.
- Coreset Subsampling: Minimax facility location via GreedyKCenterSampler.
- Memory Bank Storage: Category-isolated nominal representation storage with metadata.
- Anomaly Scoring: Nearest-neighbor patch distance scoring and bilinear heatmap generation.

Enforces strict category boundaries (bottle, metal_nut, tile) throughout the lifecycle.
"""

from __future__ import annotations

import datetime
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from .coreset import BaseCoresetSampler, GreedyKCenterSampler
from .feature_extractor import (
    FeatureExtractionOutput,
    PatchCoreError,
    PatchCoreFeatureExtractor,
)
from .memory_bank import (
    CategoryMismatchError,
    EmptyMemoryBankError,
    PatchMemoryBank,
)
from .scorer import AnomalyScoreResult, PatchCoreScorer

logger = logging.getLogger(__name__)

APPROVED_CATEGORIES: Tuple[str, ...] = ("bottle", "metal_nut", "tile")


class PatchCoreModelError(PatchCoreError):
    """Base exception for PatchCoreModel orchestration errors."""


class InvalidCategoryError(PatchCoreModelError):
    """Raised when an unapproved or invalid category is specified."""


class ModelNotFittedError(PatchCoreModelError):
    """Raised when predict, evaluate, or save is invoked on an unfitted model."""


class EmptyTrainingDataError(PatchCoreModelError):
    """Raised when fitting is attempted with an empty dataloader or dataset."""


class InvalidTrainingDataError(PatchCoreModelError):
    """Raised when training data violates the normal-only Protocol A requirement."""


class InvalidModelArtifactError(PatchCoreModelError):
    """Raised when loading a corrupted, tampered, or schema-invalid model artifact."""


@dataclass(frozen=True)
class PatchCorePrediction:
    """Container for PatchCore inference predictions.

    Attributes:
        category: Product category name for which the prediction was made.
        image_scores: Image-level anomaly score tensor of shape (B,).
        anomaly_map: Continuous pixel-level anomaly heatmap of shape (B, 1, H, W).
        patch_scores: Raw nearest-neighbor patch distance tensor of shape (B, P).
    """

    category: str
    image_scores: torch.Tensor
    anomaly_map: torch.Tensor
    patch_scores: torch.Tensor

    @property
    def image_score(self) -> float:
        """Returns scalar image anomaly score for single-sample predictions."""
        if self.image_scores.numel() == 1:
            return float(self.image_scores.item())
        raise ValueError(
            f"image_score scalar property is only valid for single-image predictions (B=1), "
            f"got batch of size {self.image_scores.numel()}"
        )


@dataclass(frozen=True)
class PatchCoreEvaluationResult:
    """Structured container for PatchCore evaluation results.

    Attributes:
        category: Product category name.
        num_samples: Total number of evaluated images.
        num_normal: Count of normal images in evaluation split.
        num_anomalous: Count of defective images in evaluation split.
        image_scores: List of scalar image anomaly scores.
        ground_truth_labels: List of binary ground-truth labels (0=normal, 1=anomalous).
        image_auroc: Area under ROC curve at image level (None if only 1 class present).
        pixel_auroc: Area under ROC curve at pixel level (None if masks not provided or single class).
    """

    category: str
    num_samples: int
    num_normal: int
    num_anomalous: int
    image_scores: List[float]
    ground_truth_labels: List[int]
    image_auroc: Optional[float]
    pixel_auroc: Optional[float]


class PatchCoreModel:
    """Unified, category-isolated PatchCore model orchestrator.

    Integrates feature extraction, coreset subsampling, memory bank storage,
    and nearest-neighbor anomaly scoring into a cohesive estimator interface.
    """

    DEFAULT_FEATURE_DIM: int = 384
    DEFAULT_SPATIAL_RESOLUTION: Tuple[int, int] = (32, 32)
    DEFAULT_TARGET_SIZE: Tuple[int, int] = (256, 256)
    DEFAULT_SAMPLING_RATIO: float = 0.10
    DEFAULT_CHUNK_SIZE: int = 256
    DEFAULT_SCORING_STRATEGY: str = "max"
    SCHEMA_VERSION: str = "1.0.0"

    def __init__(
        self,
        category: str,
        feature_extractor: Optional[PatchCoreFeatureExtractor] = None,
        memory_bank: Optional[PatchMemoryBank] = None,
        coreset_sampler: Optional[BaseCoresetSampler] = None,
        scorer: Optional[PatchCoreScorer] = None,
        pretrained: bool = True,
        sampling_ratio: float = DEFAULT_SAMPLING_RATIO,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        scoring_strategy: str = DEFAULT_SCORING_STRATEGY,
        random_state: Optional[int] = 42,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Initializes a category-specific PatchCoreModel.

        Args:
            category: Approved product category name ('bottle', 'metal_nut', 'tile').
            feature_extractor: Optional pre-configured feature extractor instance.
            memory_bank: Optional pre-populated PatchMemoryBank instance.
            coreset_sampler: Optional coreset subsampling strategy.
            scorer: Optional pre-configured PatchCoreScorer instance.
            pretrained: If True and feature_extractor is None, initializes with pretrained weights.
                If False, initializes structural weights without downloading.
            sampling_ratio: Fraction of nominal patches to retain in coreset (default: 0.10).
            chunk_size: Distance chunk size for scorer (default: 256).
            scoring_strategy: Strategy for image-level score ('max', 'top_percentile', 'mean').
            random_state: Random seed for coreset sampler determinism.
            device: Optional torch device.

        Raises:
            InvalidCategoryError: If category is not in APPROVED_CATEGORIES.
            CategoryMismatchError: If injected memory_bank does not match category.
        """
        if not isinstance(category, str) or not category.strip():
            raise InvalidCategoryError(
                f"Category must be a non-empty string in {APPROVED_CATEGORIES}, got {category!r}"
            )

        norm_cat = category.strip().lower()
        if norm_cat not in APPROVED_CATEGORIES:
            raise InvalidCategoryError(
                f"Category '{category}' is not approved. Approved categories are: {APPROVED_CATEGORIES}"
            )

        self._category: str = norm_cat
        self._device: torch.device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )
        self._feature_dim: int = self.DEFAULT_FEATURE_DIM
        self._spatial_resolution: Tuple[int, int] = self.DEFAULT_SPATIAL_RESOLUTION
        self._target_size: Tuple[int, int] = self.DEFAULT_TARGET_SIZE
        self._sampling_ratio: float = sampling_ratio
        self._chunk_size: int = chunk_size
        self._scoring_strategy: str = scoring_strategy
        self._random_state: Optional[int] = random_state

        # 1. Feature Extractor
        if feature_extractor is not None:
            if not isinstance(feature_extractor, PatchCoreFeatureExtractor):
                raise TypeError(
                    f"Expected feature_extractor to be PatchCoreFeatureExtractor, "
                    f"got {type(feature_extractor).__name__}"
                )
            self._feature_extractor = feature_extractor
        else:
            self._feature_extractor = PatchCoreFeatureExtractor(
                pretrained=pretrained,
                device=self._device,
            )

        # 2. Coreset Sampler
        if coreset_sampler is not None:
            if not isinstance(coreset_sampler, BaseCoresetSampler):
                raise TypeError(
                    f"Expected coreset_sampler to inherit from BaseCoresetSampler, "
                    f"got {type(coreset_sampler).__name__}"
                )
            self._coreset_sampler = coreset_sampler
        else:
            self._coreset_sampler = GreedyKCenterSampler(
                sampling_ratio=self._sampling_ratio,
                random_state=self._random_state,
                device=self._device,
            )

        # 3. Anomaly Scorer
        if scorer is not None:
            if not isinstance(scorer, PatchCoreScorer):
                raise TypeError(
                    f"Expected scorer to be PatchCoreScorer, got {type(scorer).__name__}"
                )
            self._scorer = scorer
        else:
            self._scorer = PatchCoreScorer(
                feature_dim=self._feature_dim,
                spatial_resolution=self._spatial_resolution,
                target_size=self._target_size,
                chunk_size=self._chunk_size,
                scoring_strategy=self._scoring_strategy,
                device=self._device,
            )

        # 4. Memory Bank
        if memory_bank is not None:
            if not isinstance(memory_bank, PatchMemoryBank):
                raise TypeError(
                    f"Expected memory_bank to be PatchMemoryBank, got {type(memory_bank).__name__}"
                )
            if memory_bank.category != self._category:
                raise CategoryMismatchError(
                    f"Injected memory bank category '{memory_bank.category}' does not match "
                    f"model category '{self._category}'"
                )
            self._memory_bank = memory_bank
            self._is_fitted: bool = not memory_bank.is_empty
        else:
            self._memory_bank = PatchMemoryBank(
                category=self._category,
                feature_dim=self._feature_dim,
                device=self._device,
            )
            self._is_fitted: bool = False

    @property
    def category(self) -> str:
        """Returns the assigned product category."""
        return self._category

    @property
    def is_fitted(self) -> bool:
        """Returns True if the model has a populated memory bank and is ready for inference."""
        return self._is_fitted and not self._memory_bank.is_empty

    @property
    def feature_dim(self) -> int:
        """Returns the patch feature dimension (384)."""
        return self._feature_dim

    @property
    def spatial_resolution(self) -> Tuple[int, int]:
        """Returns the intermediate feature map spatial grid resolution."""
        return self._spatial_resolution

    @property
    def target_size(self) -> Tuple[int, int]:
        """Returns the output anomaly map target resolution."""
        return self._target_size

    @property
    def sampling_ratio(self) -> float:
        """Returns the coreset sampling ratio."""
        return self._sampling_ratio

    @property
    def chunk_size(self) -> int:
        """Returns the scorer distance chunk size."""
        return self._chunk_size

    @property
    def scoring_strategy(self) -> str:
        """Returns the image-level anomaly scoring strategy."""
        return self._scoring_strategy

    @property
    def device(self) -> torch.device:
        """Returns the model execution device."""
        return self._device

    @property
    def memory_bank(self) -> PatchMemoryBank:
        """Returns the underlying PatchMemoryBank instance."""
        return self._memory_bank

    @property
    def feature_extractor(self) -> PatchCoreFeatureExtractor:
        """Returns the underlying PatchCoreFeatureExtractor instance."""
        return self._feature_extractor

    @property
    def coreset_sampler(self) -> BaseCoresetSampler:
        """Returns the underlying coreset sampler instance."""
        return self._coreset_sampler

    @property
    def scorer(self) -> PatchCoreScorer:
        """Returns the underlying PatchCoreScorer instance."""
        return self._scorer

    def _parse_batch(
        self, batch: Any
    ) -> Tuple[torch.Tensor, Optional[List[str]], Optional[List[bool]]]:
        """Extracts and validates image tensor, category, and anomaly metadata from a batch.

        Args:
            batch: Batch yielded by DataLoader (dict, tuple, list, or tensor).

        Returns:
            Tuple of (images_tensor, category_list_or_None, is_anomalous_list_or_None).

        Raises:
            TypeError: If batch structure is unsupported.
            InvalidTrainingDataError: If anomalous samples are detected in training data.
            CategoryMismatchError: If batch contains samples from a different category.
        """
        images: Optional[torch.Tensor] = None
        categories: Optional[List[str]] = None
        is_anomalous: Optional[List[bool]] = None

        if isinstance(batch, dict):
            if "image" not in batch:
                raise TypeError(
                    f"Batch dictionary must contain an 'image' key, found keys: {list(batch.keys())}"
                )
            images = batch["image"]

            # Category validation
            if "category" in batch:
                raw_cat = batch["category"]
                if isinstance(raw_cat, str):
                    categories = [raw_cat]
                elif isinstance(raw_cat, (list, tuple)):
                    categories = [str(c) for c in raw_cat]

            # Anomaly label checking
            for flag_key in ("is_anomalous", "is_anomaly", "label"):
                if flag_key in batch:
                    raw_flags = batch[flag_key]
                    if isinstance(raw_flags, torch.Tensor):
                        is_anomalous = [bool(f.item() != 0) for f in raw_flags]
                    elif isinstance(raw_flags, (list, tuple)):
                        is_anomalous = [bool(f) for f in raw_flags]
                    elif isinstance(raw_flags, (bool, int)):
                        is_anomalous = [bool(raw_flags)]
                    break

        elif isinstance(batch, (tuple, list)):
            if len(batch) == 0:
                raise EmptyTrainingDataError("Encountered empty batch tuple.")
            images = batch[0]
            if len(batch) > 1 and isinstance(batch[1], (torch.Tensor, list, tuple)):
                raw_labels = batch[1]
                if isinstance(raw_labels, torch.Tensor):
                    is_anomalous = [bool(f.item() != 0) for f in raw_labels]
                elif isinstance(raw_labels, (list, tuple)):
                    is_anomalous = [bool(f) for f in raw_labels]
        elif isinstance(batch, torch.Tensor):
            images = batch
        else:
            raise TypeError(
                f"Unsupported batch type: {type(batch).__name__}. Expected dict, tuple, list, or Tensor."
            )

        if not isinstance(images, torch.Tensor):
            raise TypeError(
                f"Batch image must be a torch.Tensor, got {type(images).__name__}"
            )

        return images, categories, is_anomalous

    @torch.no_grad()
    def fit(self, train_dataloader: Any) -> PatchCoreModel:
        """Extracts nominal patch representations, subsamples via coreset, and populates memory bank.

        Args:
            train_dataloader: PyTorch DataLoader yielding normal-only training images.

        Returns:
            self: The fitted PatchCoreModel instance.

        Raises:
            EmptyTrainingDataError: If train_dataloader yields zero batches.
            CategoryMismatchError: If batch categories mismatch model category.
            InvalidTrainingDataError: If anomalous samples are detected in training data.
        """
        collected_patches: List[torch.Tensor] = []
        total_samples = 0

        for batch_idx, batch in enumerate(train_dataloader):
            images, batch_categories, is_anomalous = self._parse_batch(batch)

            # 1. Category Isolation Check
            if batch_categories is not None:
                for c in batch_categories:
                    if c.strip().lower() != self._category:
                        raise CategoryMismatchError(
                            f"Category mismatch in training batch {batch_idx}! "
                            f"Model is configured for '{self._category}', got sample with category '{c}'."
                        )

            # 2. Strict Protocol A Check (Zero Anomalous Samples Allowed in Train)
            if is_anomalous is not None:
                anomalous_indices = [
                    idx for idx, flag in enumerate(is_anomalous) if flag
                ]
                if anomalous_indices:
                    raise InvalidTrainingDataError(
                        f"Protocol Violation in training batch {batch_idx}! PatchCore training data "
                        f"must contain exclusively normal (defect-free) samples. Detected "
                        f"{len(anomalous_indices)} anomalous samples at batch indices {anomalous_indices}."
                    )

            if images.dim() == 3:
                images = images.unsqueeze(0)
            elif images.dim() != 4:
                raise ValueError(
                    f"Expected 3D (3, H, W) or 4D (B, 3, H, W) image tensor, got {images.shape}"
                )

            batch_size = images.shape[0]
            if batch_size == 0:
                continue

            total_samples += batch_size

            # 3. Extract multi-scale patch embeddings
            images_device = images.to(self._device)
            feat_out: FeatureExtractionOutput = self._feature_extractor.extract(
                images_device
            )
            # feat_out.patches: (B, 1024, 384)
            b, p, d = feat_out.patches.shape
            flat_patches = (
                feat_out.patches.reshape(b * p, d).cpu()
            )  # Store on CPU during aggregation
            collected_patches.append(flat_patches)

        if total_samples == 0 or not collected_patches:
            raise EmptyTrainingDataError(
                f"Cannot fit PatchCoreModel for category '{self._category}': training dataloader "
                f"yielded zero samples."
            )

        # 4. Aggregate all nominal patch representations
        all_patches = torch.cat(collected_patches, dim=0)
        total_nominal_patches = all_patches.shape[0]

        logger.info(
            f"Fitting PatchCoreModel[{self._category}]: Aggregated {total_nominal_patches} patches "
            f"from {total_samples} nominal training images."
        )

        # 5. Apply Greedy K-Center Coreset Reduction
        coreset_result = self._coreset_sampler.sample(all_patches)
        coreset_features = coreset_result.coreset_features

        # 6. Populate Category-Isolated PatchMemoryBank
        self._memory_bank = PatchMemoryBank(
            category=self._category,
            feature_dim=self._feature_dim,
            device=self._device,
        )
        self._memory_bank.add(coreset_features, category=self._category)

        # Annotate provenance metadata
        self._memory_bank.set_metadata_extra(
            {
                "is_coreset": True,
                "source_images": total_samples,
                "source_patches": total_nominal_patches,
                "coreset_patches": coreset_features.shape[0],
                "sampling_ratio": self._sampling_ratio,
                "sampler": type(self._coreset_sampler).__name__,
            }
        )

        self._is_fitted = True
        logger.info(
            f"Fitted PatchCoreModel[{self._category}]: Retained {coreset_features.shape[0]} "
            f"nominal coreset patches ({self._sampling_ratio * 100:.1f}% subsampling)."
        )
        return self

    @torch.no_grad()
    def predict(self, image: Union[torch.Tensor, Any]) -> PatchCorePrediction:
        """Executes defect detection inference on a query image or image batch.

        Args:
            image: Image tensor of shape (3, H, W) or (B, 3, H, W).

        Returns:
            PatchCorePrediction containing category, image_scores, anomaly_map, and patch_scores.

        Raises:
            ModelNotFittedError: If model has not been fitted or loaded.
            TypeError: If image is not a torch.Tensor.
            ValueError: If image dimensions or values are invalid.
        """
        if not self.is_fitted:
            raise ModelNotFittedError(
                f"Cannot run predict() on unfitted PatchCoreModel for category '{self._category}'. "
                f"Fit the model using fit() or restore state with load() before inference."
            )

        if isinstance(image, dict) and "image" in image:
            image = image["image"]

        if not isinstance(image, torch.Tensor):
            raise TypeError(
                f"Expected image to be a torch.Tensor, got {type(image).__name__}"
            )

        if image.dim() == 3:
            image = image.unsqueeze(0)
        elif image.dim() != 4:
            raise ValueError(
                f"Expected image tensor to have 3 or 4 dimensions, got {image.dim()}D with shape {tuple(image.shape)}"
            )

        image_device = image.to(self._device)

        # 1. Feature extraction
        feat_out: FeatureExtractionOutput = self._feature_extractor.extract(
            image_device
        )

        # 2. Nearest-neighbor distance scoring
        score_res: AnomalyScoreResult = self._scorer.score(
            feat_out.patches,
            memory_bank=self._memory_bank,
            expected_category=self._category,
        )

        return PatchCorePrediction(
            category=self._category,
            image_scores=score_res.image_scores,
            anomaly_map=score_res.anomaly_map,
            patch_scores=score_res.patch_scores,
        )

    def save(self, path: Union[str, Path]) -> Path:
        """Atomically saves the fitted PatchCoreModel state and memory bank embeddings to disk.

        Args:
            path: Target file path (.pt or .pth).

        Returns:
            Path to the saved artifact.

        Raises:
            ModelNotFittedError: If attempting to save an unfitted model.
        """
        if not self.is_fitted:
            raise ModelNotFittedError(
                f"Cannot save an unfitted PatchCoreModel for category '{self._category}'."
            )

        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "schema_version": self.SCHEMA_VERSION,
            "model_type": "PatchCoreModel",
            "category": self._category,
            "feature_dim": self._feature_dim,
            "spatial_resolution": self._spatial_resolution,
            "target_size": self._target_size,
            "chunk_size": self._chunk_size,
            "scoring_strategy": self._scoring_strategy,
            "sampling_ratio": self._sampling_ratio,
            "is_fitted": True,
            "embeddings": self._memory_bank.get_embeddings(clone=False).cpu(),
            "memory_bank_metadata": asdict(self._memory_bank.get_metadata()),
            "saved_at_utc": datetime.datetime.now(
                datetime.timezone.utc
            ).isoformat(),
        }

        # Atomic write: save to temporary file then replace
        temp_path = target_path.with_suffix(target_path.suffix + ".tmp")
        try:
            torch.save(payload, temp_path)
            temp_path.replace(target_path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

        logger.info(
            f"Saved PatchCoreModel[{self._category}] artifact to {target_path}"
        )
        return target_path

    @classmethod
    def load(
        cls,
        path: Union[str, Path],
        category: Optional[str] = None,
        feature_extractor: Optional[PatchCoreFeatureExtractor] = None,
        coreset_sampler: Optional[BaseCoresetSampler] = None,
        scorer: Optional[PatchCoreScorer] = None,
        pretrained: bool = False,
        device: Optional[Union[str, torch.device]] = None,
    ) -> PatchCoreModel:
        """Loads a saved PatchCoreModel artifact with strict category validation and secure deserialization.

        Args:
            path: Path to the saved model artifact.
            category: Optional expected category name to enforce category isolation.
            feature_extractor: Optional feature extractor instance to inject.
            coreset_sampler: Optional coreset sampler instance.
            scorer: Optional scorer instance.
            pretrained: Whether to initialize feature extractor as pretrained if not injected.
            device: Optional torch device.

        Returns:
            Fitted PatchCoreModel restored from the artifact.

        Raises:
            FileNotFoundError: If artifact does not exist.
            InvalidModelArtifactError: If artifact format or metadata is invalid.
            CategoryMismatchError: If artifact category mismatches expected category.
        """
        artifact_path = Path(path)
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found at {artifact_path}"
            )

        # Secure deserialization: enforce weights_only=True
        try:
            payload = torch.load(
                artifact_path, map_location="cpu", weights_only=True
            )
        except Exception as e:
            raise InvalidModelArtifactError(
                f"Failed to securely deserialize model artifact at {artifact_path}: {e}"
            ) from e

        if not isinstance(payload, dict):
            raise InvalidModelArtifactError(
                f"Corrupted artifact: expected dictionary payload, got {type(payload).__name__}"
            )

        if payload.get("model_type") != "PatchCoreModel":
            raise InvalidModelArtifactError(
                f"Artifact model_type mismatch: expected 'PatchCoreModel', got '{payload.get('model_type')}'"
            )

        artifact_cat = payload.get("category", "")
        if not artifact_cat or artifact_cat not in APPROVED_CATEGORIES:
            raise InvalidCategoryError(
                f"Artifact category '{artifact_cat}' is not in approved categories {APPROVED_CATEGORIES}"
            )

        if category is not None:
            norm_expected = category.strip().lower()
            if artifact_cat != norm_expected:
                raise CategoryMismatchError(
                    f"Category mismatch on load! Expected category '{norm_expected}', "
                    f"but artifact was built for category '{artifact_cat}'."
                )

        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, torch.Tensor):
            raise InvalidModelArtifactError(
                "Artifact payload is missing valid 'embeddings' tensor."
            )

        if embeddings.dim() != 2 or embeddings.shape[0] == 0:
            raise InvalidModelArtifactError(
                f"Artifact embeddings must be a non-empty 2D tensor, got shape {tuple(embeddings.shape)}"
            )

        feat_dim = payload.get("feature_dim", cls.DEFAULT_FEATURE_DIM)
        if embeddings.shape[1] != feat_dim:
            raise InvalidModelArtifactError(
                f"Artifact embeddings dimension ({embeddings.shape[1]}) mismatches feature_dim ({feat_dim})"
            )

        # Reconstruct populated PatchMemoryBank
        target_device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )
        memory_bank = PatchMemoryBank(
            category=artifact_cat,
            feature_dim=feat_dim,
            device=target_device,
        )
        memory_bank.add(embeddings.to(target_device), category=artifact_cat)

        # Restore extra metadata if present
        meta_dict = payload.get("memory_bank_metadata", {})
        if isinstance(meta_dict, dict) and "extra_info" in meta_dict:
            extra = meta_dict["extra_info"]
            if isinstance(extra, dict):
                memory_bank.set_metadata_extra(extra)

        # Instantiate model orchestrator
        model = cls(
            category=artifact_cat,
            feature_extractor=feature_extractor,
            memory_bank=memory_bank,
            coreset_sampler=coreset_sampler,
            scorer=scorer,
            pretrained=pretrained,
            sampling_ratio=payload.get(
                "sampling_ratio", cls.DEFAULT_SAMPLING_RATIO
            ),
            chunk_size=payload.get("chunk_size", cls.DEFAULT_CHUNK_SIZE),
            scoring_strategy=payload.get(
                "scoring_strategy", cls.DEFAULT_SCORING_STRATEGY
            ),
            device=target_device,
        )

        logger.info(
            f"Successfully loaded PatchCoreModel[{artifact_cat}] from {artifact_path}"
        )
        return model

    @torch.no_grad()
    def evaluate(self, dataloader: Any) -> PatchCoreEvaluationResult:
        """Evaluates the fitted PatchCoreModel across a validation or test dataloader.

        Computes image-level and (optionally) pixel-level AUROC without modifying model state,
        calibrating thresholds, or leaking evaluation labels.

        Args:
            dataloader: DataLoader yielding evaluation images, category, and ground-truth labels.

        Returns:
            PatchCoreEvaluationResult with comprehensive score distributions and AUROC metrics.

        Raises:
            ModelNotFittedError: If model is not fitted.
            EmptyTrainingDataError: If dataloader is empty.
        """
        if not self.is_fitted:
            raise ModelNotFittedError(
                f"Cannot evaluate unfitted PatchCoreModel for category '{self._category}'."
            )

        all_image_scores: List[float] = []
        all_gt_labels: List[int] = []
        pixel_preds: List[torch.Tensor] = []
        pixel_gts: List[torch.Tensor] = []
        total_samples = 0

        for batch_idx, batch in enumerate(dataloader):
            images, batch_categories, is_anomalous = self._parse_batch(batch)

            if batch_categories is not None:
                for c in batch_categories:
                    if c.strip().lower() != self._category:
                        raise CategoryMismatchError(
                            f"Category mismatch in evaluation batch {batch_idx}! "
                            f"Model is for '{self._category}', got '{c}'."
                        )

            prediction = self.predict(images)
            b = prediction.image_scores.shape[0]
            total_samples += b

            # Collect image scores
            scores_list = prediction.image_scores.cpu().tolist()
            all_image_scores.extend(scores_list)

            # Collect ground truth labels
            if is_anomalous is not None:
                gt_list = [1 if flag else 0 for flag in is_anomalous]
                all_gt_labels.extend(gt_list)

            # Check if ground truth masks are provided in batch for pixel-level AUROC
            if isinstance(batch, dict) and "mask" in batch:
                mask = batch["mask"]
                if isinstance(mask, torch.Tensor):
                    # prediction.anomaly_map: (B, 1, H, W)
                    # mask: (B, 1, H, W)
                    pred_map = prediction.anomaly_map.cpu()
                    gt_map = (mask > 0.5).to(torch.int32).cpu()
                    pixel_preds.append(pred_map.flatten())
                    pixel_gts.append(gt_map.flatten())

        if total_samples == 0:
            raise EmptyTrainingDataError(
                f"Cannot evaluate PatchCoreModel for category '{self._category}': dataloader yielded 0 samples."
            )

        num_anomalous = sum(all_gt_labels) if all_gt_labels else 0
        num_normal = total_samples - num_anomalous

        # Compute image-level AUROC if both classes are present
        image_auroc: Optional[float] = None
        if len(all_gt_labels) == total_samples and len(set(all_gt_labels)) > 1:
            try:
                from sklearn.metrics import roc_auc_score

                image_auroc = float(
                    roc_auc_score(all_gt_labels, all_image_scores)
                )
            except Exception as e:
                logger.warning(f"Could not compute image AUROC: {e}")

        # Compute pixel-level AUROC if masks were collected and contain both classes
        pixel_auroc: Optional[float] = None
        if pixel_preds and pixel_gts:
            all_px_preds = torch.cat(pixel_preds, dim=0).numpy()
            all_px_gts = torch.cat(pixel_gts, dim=0).numpy()
            if len(set(all_px_gts.tolist())) > 1:
                try:
                    from sklearn.metrics import roc_auc_score

                    pixel_auroc = float(
                        roc_auc_score(all_px_gts, all_px_preds)
                    )
                except Exception as e:
                    logger.warning(f"Could not compute pixel AUROC: {e}")

        return PatchCoreEvaluationResult(
            category=self._category,
            num_samples=total_samples,
            num_normal=num_normal,
            num_anomalous=num_anomalous,
            image_scores=all_image_scores,
            ground_truth_labels=all_gt_labels,
            image_auroc=image_auroc,
            pixel_auroc=pixel_auroc,
        )
