"""VisionInspect AI - PatchCore Anomaly Scorer Module.

Provides modular, inference-only anomaly scoring for PatchCore:
- Computes nearest-neighbor Euclidean distance between query patch features
  and category-isolated nominal memory bank embeddings.
- Employs chunked distance evaluation to preserve memory scalability on large memory banks.
- Generates 2D spatial anomaly maps via bilinear upsampling from patch grid to image resolution.
- Derives calibrated image-level anomaly scores via configurable aggregation strategies.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional, Tuple, Union

import torch
import torch.nn.functional as F

from .memory_bank import CategoryMismatchError, EmptyMemoryBankError, PatchMemoryBank

logger = logging.getLogger(__name__)


class PatchCoreScorerError(Exception):
    """Base exception for PatchCore anomaly scorer errors."""


class ScorerDimensionMismatchError(PatchCoreScorerError):
    """Raised when query patch dimensions or spatial resolution mismatch expected configuration."""


class ScorerInvalidInputError(PatchCoreScorerError):
    """Raised when query input tensor fails structural, rank, or numerical integrity checks."""


@dataclass(frozen=True)
class AnomalyScoreResult:
    """Container for PatchCore anomaly scoring results.

    Attributes:
        anomaly_map: Continuous pixel-level anomaly heatmap of shape (B, 1, H, W).
        image_scores: Image-level anomaly score tensor of shape (B,).
        patch_scores: Raw nearest-neighbor patch distance tensor of shape (B, P).
    """

    anomaly_map: torch.Tensor
    image_scores: torch.Tensor
    patch_scores: torch.Tensor


class PatchCoreScorer:
    """Modular anomaly scorer for PatchCore defect inspection.

    Computes patch-level anomaly scores via nearest-neighbor Euclidean distance
    against nominal patch representations stored in a category-isolated PatchMemoryBank.
    Reconstructs spatial patch grids, bilinearly interpolates to input resolution,
    and derives calibrated image-level anomaly scores.

    Features:
    - Configurable chunk size to prevent out-of-memory (OOM) allocation during pairwise distance calculation.
    - Strict input validation (rank, dimensions, patch count, NaN/Inf checks).
    - Category boundary enforcement against target PatchMemoryBank.
    - Multiple configurable image-level scoring strategies ('max', 'top_percentile', 'mean').
    """

    DEFAULT_FEATURE_DIM: int = 384
    DEFAULT_SPATIAL_RESOLUTION: Tuple[int, int] = (32, 32)
    DEFAULT_TARGET_SIZE: Tuple[int, int] = (256, 256)
    DEFAULT_CHUNK_SIZE: int = 256
    SUPPORTED_STRATEGIES: Tuple[str, ...] = ("max", "top_percentile", "mean")

    def __init__(
        self,
        feature_dim: int = DEFAULT_FEATURE_DIM,
        spatial_resolution: Tuple[int, int] = DEFAULT_SPATIAL_RESOLUTION,
        target_size: Tuple[int, int] = DEFAULT_TARGET_SIZE,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        scoring_strategy: str = "max",
        top_percentile: float = 0.05,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Initializes the PatchCoreScorer.

        Args:
            feature_dim: Expected feature dimension of patch vectors (default: 384).
            spatial_resolution: Tuple of (H_feat, W_feat) of feature grid (default: (32, 32)).
            target_size: Tuple of (H_img, W_img) for output anomaly map (default: (256, 256)).
            chunk_size: Number of query patch vectors to evaluate per distance chunk (default: 256).
            scoring_strategy: Strategy for image-level score ('max', 'top_percentile', 'mean').
            top_percentile: Fraction of top patch scores to average when strategy='top_percentile' (default: 0.05).
            device: Optional torch device for distance computation.

        Raises:
            ValueError: If any parameter fails validation checks.
        """
        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")

        if (
            len(spatial_resolution) != 2
            or spatial_resolution[0] <= 0
            or spatial_resolution[1] <= 0
        ):
            raise ValueError(
                f"spatial_resolution must be a tuple of two positive integers, got {spatial_resolution}"
            )

        if len(target_size) != 2 or target_size[0] <= 0 or target_size[1] <= 0:
            raise ValueError(
                f"target_size must be a tuple of two positive integers, got {target_size}"
            )

        if chunk_size <= 0:
            raise ValueError(f"chunk_size must be positive, got {chunk_size}")

        if scoring_strategy not in self.SUPPORTED_STRATEGIES:
            raise ValueError(
                f"Unsupported scoring_strategy '{scoring_strategy}'. "
                f"Must be one of {self.SUPPORTED_STRATEGIES}"
            )

        if not (0.0 < top_percentile <= 1.0):
            raise ValueError(
                f"top_percentile must be in range (0.0, 1.0], got {top_percentile}"
            )

        self._feature_dim = feature_dim
        self._spatial_resolution = spatial_resolution
        self._target_size = target_size
        self._chunk_size = chunk_size
        self._scoring_strategy = scoring_strategy
        self._top_percentile = top_percentile
        self._device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )

    @property
    def feature_dim(self) -> int:
        """Returns the expected feature dimension (384)."""
        return self._feature_dim

    @property
    def spatial_resolution(self) -> Tuple[int, int]:
        """Returns the intermediate feature map spatial resolution (H_feat, W_feat)."""
        return self._spatial_resolution

    @property
    def num_patches(self) -> int:
        """Returns the expected number of patches per image (H_feat * W_feat)."""
        return self._spatial_resolution[0] * self._spatial_resolution[1]

    @property
    def target_size(self) -> Tuple[int, int]:
        """Returns the output anomaly map target resolution (H_img, W_img)."""
        return self._target_size

    @property
    def chunk_size(self) -> int:
        """Returns the chunk size used for distance calculation."""
        return self._chunk_size

    @property
    def scoring_strategy(self) -> str:
        """Returns the image-level anomaly scoring strategy."""
        return self._scoring_strategy

    @property
    def top_percentile(self) -> float:
        """Returns the top percentile fraction used for 'top_percentile' scoring."""
        return self._top_percentile

    @property
    def device(self) -> torch.device:
        """Returns the assigned torch device."""
        return self._device

    def _validate_query(
        self, query_patches: torch.Tensor
    ) -> Tuple[torch.Tensor, int, int]:
        """Validates query patch tensor structure, shape, and numerical integrity.

        Args:
            query_patches: Query tensor of shape (B, P, D) or (P, D).

        Returns:
            Tuple of (reshaped_query (B, P, D), batch_size B, num_patches P).

        Raises:
            ScorerInvalidInputError: If tensor is invalid type, rank, or contains NaN/Inf.
            ScorerDimensionMismatchError: If feature dimension or patch count mismatches configuration.
        """
        if not isinstance(query_patches, torch.Tensor):
            raise ScorerInvalidInputError(
                f"Expected query_patches to be a torch.Tensor, got {type(query_patches).__name__}"
            )

        if query_patches.dim() == 2:
            query_patches = query_patches.unsqueeze(0)
        elif query_patches.dim() != 3:
            raise ScorerInvalidInputError(
                f"query_patches must be 2D (P, D) or 3D (B, P, D), got {query_patches.dim()}D "
                f"with shape {tuple(query_patches.shape)}"
            )

        batch_size, num_patches, feat_dim = query_patches.shape

        if batch_size < 1:
            raise ScorerInvalidInputError(
                f"Batch size must be at least 1, got {batch_size}"
            )

        if feat_dim != self._feature_dim:
            raise ScorerDimensionMismatchError(
                f"Feature dimension mismatch: expected {self._feature_dim}, got {feat_dim} "
                f"in shape {tuple(query_patches.shape)}"
            )

        expected_patches = self.num_patches
        if num_patches != expected_patches:
            raise ScorerDimensionMismatchError(
                f"Patch count mismatch: expected {expected_patches} ({self._spatial_resolution[0]}x"
                f"{self._spatial_resolution[1]}), got {num_patches} in shape {tuple(query_patches.shape)}"
            )

        if not torch.isfinite(query_patches).all():
            raise ScorerInvalidInputError(
                "query_patches contains non-finite values (NaN or Inf)."
            )

        return query_patches, batch_size, num_patches

    def _compute_patch_distances(
        self,
        query_flat: torch.Tensor,
        memory_features: torch.Tensor,
    ) -> torch.Tensor:
        """Computes minimum Euclidean distance to memory bank features for each query patch.

        Processes query patches in chunks to prevent large intermediate distance matrix allocation.

        Args:
            query_flat: Flattened query patches of shape (N_queries, D).
            memory_features: Nominal memory bank embeddings of shape (M, D).

        Returns:
            Minimum distance tensor of shape (N_queries,).
        """
        target_device = self._device
        bank_features = memory_features.to(
            device=target_device, dtype=torch.float32
        )
        query_flat = query_flat.to(device=target_device, dtype=torch.float32)

        total_queries = query_flat.shape[0]
        min_distances = []

        for start_idx in range(0, total_queries, self._chunk_size):
            end_idx = min(start_idx + self._chunk_size, total_queries)
            query_chunk = query_flat[start_idx:end_idx]

            # Compute pairwise Euclidean distance matrix: (C, M)
            chunk_dists = torch.cdist(query_chunk, bank_features, p=2.0)

            # Find nearest neighbor distance for each patch in chunk: (C,)
            chunk_min_dist, _ = torch.min(chunk_dists, dim=1)
            min_distances.append(chunk_min_dist)

        return torch.cat(min_distances, dim=0)

    def _generate_anomaly_map(
        self, patch_scores: torch.Tensor, batch_size: int
    ) -> torch.Tensor:
        """Reshapes patch scores into a 2D spatial grid and bilinearly interpolates to target resolution.

        Args:
            patch_scores: Patch distances of shape (B, P).
            batch_size: Batch size B.

        Returns:
            Continuous anomaly heatmap of shape (B, 1, H_target, W_target).
        """
        h_feat, w_feat = self._spatial_resolution
        patch_grid = patch_scores.reshape(batch_size, 1, h_feat, w_feat)

        anomaly_map = F.interpolate(
            patch_grid,
            size=self._target_size,
            mode="bilinear",
            align_corners=False,
        )
        return anomaly_map

    def _compute_image_scores(self, patch_scores: torch.Tensor) -> torch.Tensor:
        """Derives image-level anomaly scores from patch distance distributions.

        Args:
            patch_scores: Patch distances of shape (B, P).

        Returns:
            Image-level anomaly score tensor of shape (B,).
        """
        if self._scoring_strategy == "max":
            image_scores, _ = torch.max(patch_scores, dim=1)
        elif self._scoring_strategy == "top_percentile":
            p = patch_scores.shape[1]
            k = max(1, int(round(p * self._top_percentile)))
            topk_vals, _ = torch.topk(patch_scores, k=k, dim=1)
            image_scores = torch.mean(topk_vals, dim=1)
        elif self._scoring_strategy == "mean":
            image_scores = torch.mean(patch_scores, dim=1)
        else:
            raise ValueError(
                f"Unknown scoring strategy '{self._scoring_strategy}'"
            )

        return image_scores

    @torch.no_grad()
    def score(
        self,
        query_patches: torch.Tensor,
        memory_bank: PatchMemoryBank,
        expected_category: Optional[str] = None,
    ) -> AnomalyScoreResult:
        """Evaluates query patch features against a category-isolated PatchMemoryBank.

        Args:
            query_patches: Patch features of shape (B, P, D) or (P, D).
            memory_bank: Populated category-isolated PatchMemoryBank instance.
            expected_category: Optional category string to enforce category isolation.

        Returns:
            AnomalyScoreResult containing anomaly_map (B, 1, H, W),
            image_scores (B,), and patch_scores (B, P).

        Raises:
            TypeError: If memory_bank is not a PatchMemoryBank instance.
            EmptyMemoryBankError: If memory_bank is unpopulated.
            CategoryMismatchError: If expected_category mismatches memory_bank.category.
            ScorerInvalidInputError: If query fails structural or numerical integrity checks.
            ScorerDimensionMismatchError: If query shape mismatches configured dimensions.
        """
        if not isinstance(memory_bank, PatchMemoryBank):
            raise TypeError(
                f"Expected memory_bank to be an instance of PatchMemoryBank, got {type(memory_bank).__name__}"
            )

        if memory_bank.is_empty:
            raise EmptyMemoryBankError(
                f"Cannot score against empty memory bank for category '{memory_bank.category}'."
            )

        if expected_category is not None:
            norm_expected = expected_category.strip().lower()
            if memory_bank.category != norm_expected:
                raise CategoryMismatchError(
                    f"Category mismatch in scorer! Expected category '{norm_expected}', "
                    f"but memory bank belongs to category '{memory_bank.category}'."
                )

        # 1. Validate query input
        query_3d, batch_size, num_patches = self._validate_query(query_patches)

        # 2. Extract bank embeddings (zero-copy read for internal performance)
        bank_features = memory_bank.get_embeddings(clone=False)

        if bank_features.shape[1] != self._feature_dim:
            raise ScorerDimensionMismatchError(
                f"Memory bank feature dimension ({bank_features.shape[1]}) mismatches "
                f"scorer feature dimension ({self._feature_dim})."
            )

        # 3. Compute nearest neighbor patch distances using chunking
        query_flat = query_3d.reshape(batch_size * num_patches, self._feature_dim)
        flat_distances = self._compute_patch_distances(
            query_flat, bank_features
        )
        patch_scores = flat_distances.reshape(batch_size, num_patches)

        # 4. Generate continuous anomaly heatmap via bilinear upsampling
        anomaly_map = self._generate_anomaly_map(patch_scores, batch_size)

        # 5. Derive calibrated image-level anomaly scores
        image_scores = self._compute_image_scores(patch_scores)

        return AnomalyScoreResult(
            anomaly_map=anomaly_map,
            image_scores=image_scores,
            patch_scores=patch_scores,
        )
