"""VisionInspect AI - PatchCore Feature Extractor Module.

Provides modular, inference-only multi-scale feature extraction for PatchCore anomaly detection.
Aggregates intermediate representations from ResNet18 Layer2 and Layer3 into 384-dimensional patch vectors.
Strictly governs pretrained weight availability with zero silent fallback to random weights.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

logger = logging.getLogger(__name__)


class WeightStatus(str, Enum):
    """Status of model backbone weights."""

    PRETRAINED_CACHED = "pretrained_cached"
    PRETRAINED_OFFLINE = "pretrained_offline"
    STRUCTURAL_UNINITIALIZED = "structural_uninitialized"
    BLOCKED_MISSING_WEIGHTS = "blocked_missing_weights"


class PatchCoreError(Exception):
    """Base exception for PatchCore module errors."""


class PretrainedWeightsUnavailableError(PatchCoreError):
    """Raised when pretrained weights are requested but the authorized checkpoint is unavailable."""


class InvalidInputTensorError(PatchCoreError):
    """Raised when an input tensor fails dimensional or value integrity checks."""


@dataclass(frozen=True)
class FeatureExtractionOutput:
    """Container for multi-scale feature extraction results."""

    patches: torch.Tensor             # Shape: (B, H*W, C), e.g. (B, 1024, 384)
    feature_map: torch.Tensor         # Shape: (B, C, H, W), e.g. (B, 384, 32, 32)
    layer2_features: torch.Tensor     # Shape: (B, 128, 32, 32)
    layer3_features: torch.Tensor     # Shape: (B, 256, 16, 16)
    layer3_upsampled: torch.Tensor    # Shape: (B, 256, 32, 32)
    spatial_resolution: Tuple[int, int]  # (32, 32)
    feature_dim: int                  # 384


class PatchCoreFeatureExtractor(nn.Module):
    """Inference-only multi-scale feature extractor for PatchCore anomaly detection.

    Extracts and aligns intermediate representations from ResNet18 Layer2 (128-d, 32x32)
    and Layer3 (256-d, 16x16), bilinearly upsampling Layer3 to match Layer2 spatial dimensions.
    The concatenated 384-dimensional features are flattened into 1,024 local patch tokens per image.

    Parameters are permanently frozen and the model is locked in evaluation mode.
    Pretrained weight presence is strictly observable and governed.
    """

    FEATURE_DIM: int = 384
    EXPECTED_CHANNELS: int = 3
    EXPECTED_SPATIAL_SIZE: int = 256
    DEFAULT_CHECKPOINT_NAME: str = "resnet18-f37072fd.pth"

    def __init__(
        self,
        pretrained: bool = False,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Initializes the PatchCoreFeatureExtractor.

        Args:
            pretrained: Whether to load ImageNet-pretrained weights. If True and the checkpoint
                is unavailable locally, raises PretrainedWeightsUnavailableError.
            checkpoint_path: Optional explicit path to the resnet18 checkpoint file. If None,
                checks the default torch hub checkpoints cache directory.
            device: Optional torch device for execution (defaults to CPU).

        Raises:
            PretrainedWeightsUnavailableError: If pretrained=True is requested but no authorized
                checkpoint exists on disk.
        """
        super().__init__()
        self._target_device = torch.device(device) if device is not None else torch.device("cpu")
        self._checkpoint_path: Optional[Path] = Path(checkpoint_path) if checkpoint_path else None
        self._is_pretrained: bool = False
        self._weight_status: WeightStatus = WeightStatus.STRUCTURAL_UNINITIALIZED

        # 1. Resolve and Load Backbone with Strict Weight Governance
        backbone = self._initialize_backbone(pretrained=pretrained)

        # 2. Extract Required ResNet18 Sub-Modules
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        # 3. Permanently Freeze All Parameters (Zero Gradients for PatchCore)
        for param in self.parameters():
            param.requires_grad = False

        # 4. Lock in Evaluation Mode and Move to Target Device
        self.eval()
        self.to(self._target_device)

        logger.info(
            "PatchCoreFeatureExtractor initialized (pretrained=%s, status=%s, device=%s)",
            self._is_pretrained,
            self._weight_status.value,
            self._target_device,
        )

    def _initialize_backbone(self, pretrained: bool) -> models.ResNet:
        """Initializes the ResNet18 backbone, strictly preventing silent weight substitution."""
        if not pretrained:
            logger.warning(
                "Initializing ResNet18 structurally with weights=None. "
                "Feature outputs must NOT be claimed as ImageNet-pretrained."
            )
            self._is_pretrained = False
            self._weight_status = WeightStatus.STRUCTURAL_UNINITIALIZED
            return models.resnet18(weights=None)

        # Pretrained requested: locate valid local checkpoint
        resolved_path = self._resolve_checkpoint_path()
        if resolved_path is None or not resolved_path.is_file():
            self._weight_status = WeightStatus.BLOCKED_MISSING_WEIGHTS
            raise PretrainedWeightsUnavailableError(
                f"Pretrained ResNet18 checkpoint '{self.DEFAULT_CHECKPOINT_NAME}' is unavailable. "
                f"Searched location: {resolved_path or 'torch hub cache'}. "
                "Automated network downloads are restricted by project governance. "
                "Please place the authorized checkpoint file locally before requesting pretrained=True."
            )

        is_explicit_path = (self._checkpoint_path is not None)
        try:
            logger.info("Loading authorized ResNet18 checkpoint from: %s", resolved_path)
            state_dict = torch.load(resolved_path, map_location="cpu", weights_only=True)
            if not isinstance(state_dict, dict) or not state_dict:
                raise ValueError(
                    f"Checkpoint payload at '{resolved_path}' must be a non-empty state_dict dictionary."
                )
            backbone = models.resnet18(weights=None)
            backbone.load_state_dict(state_dict, strict=True)
            self._is_pretrained = True
            self._weight_status = (
                WeightStatus.PRETRAINED_OFFLINE if is_explicit_path else WeightStatus.PRETRAINED_CACHED
            )
            self._checkpoint_path = resolved_path
            return backbone
        except Exception as e:
            self._weight_status = WeightStatus.BLOCKED_MISSING_WEIGHTS
            raise PretrainedWeightsUnavailableError(
                f"Failed to load checkpoint from '{resolved_path}': {e}"
            ) from e

    def _resolve_checkpoint_path(self) -> Optional[Path]:
        """Resolves the candidate checkpoint path on the local filesystem."""
        if self._checkpoint_path is not None:
            return self._checkpoint_path

        hub_dir = Path(torch.hub.get_dir())
        default_cached = hub_dir / "checkpoints" / self.DEFAULT_CHECKPOINT_NAME
        return default_cached

    @property
    def is_pretrained(self) -> bool:
        """Returns True only if official pretrained weights were successfully loaded."""
        return self._is_pretrained

    @property
    def weight_status(self) -> WeightStatus:
        """Returns the current weight governance and initialization status."""
        return self._weight_status

    @property
    def checkpoint_path(self) -> Optional[Path]:
        """Returns the path to the loaded checkpoint, if any."""
        return self._checkpoint_path

    @property
    def device(self) -> torch.device:
        """Returns the active execution device."""
        return self._target_device

    @property
    def feature_dim(self) -> int:
        """Returns the patch embedding dimension (384)."""
        return self.FEATURE_DIM

    def _validate_input_tensor(self, x: torch.Tensor) -> None:
        """Validates dimensional, type, and value integrity of input batch."""
        if not isinstance(x, torch.Tensor):
            raise InvalidInputTensorError(f"Expected torch.Tensor input, got {type(x).__name__}")

        if x.dim() != 4:
            raise InvalidInputTensorError(
                f"Expected 4D input tensor (B, C, H, W), got {x.dim()}D tensor with shape {tuple(x.shape)}"
            )

        b, c, h, w = x.shape
        if c != self.EXPECTED_CHANNELS:
            raise InvalidInputTensorError(
                f"Expected {self.EXPECTED_CHANNELS} input channels (RGB), got {c} in tensor shape {tuple(x.shape)}"
            )

        if h < 32 or w < 32:
            raise InvalidInputTensorError(
                f"Input spatial resolution ({h}x{w}) is too small for Layer3 pooling (min 32x32 required)"
            )

        if not x.is_floating_point():
            raise InvalidInputTensorError(
                f"Input tensor must be a floating-point type, got {x.dtype}"
            )

        if torch.isnan(x).any():
            raise InvalidInputTensorError("Input tensor contains NaN values")

        if torch.isinf(x).any():
            raise InvalidInputTensorError("Input tensor contains infinite (Inf) values")

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Extracts and flattens multi-scale patch embeddings.

        Args:
            x: Input RGB image batch of shape (B, 3, H, W).

        Returns:
            Flattened patch embedding tensor of shape (B, H_p * W_p, 384).
            For a (B, 3, 256, 256) input, returns (B, 1024, 384).
        """
        output = self.forward_detailed(x)
        return output.patches

    @torch.no_grad()
    def forward_detailed(self, x: torch.Tensor) -> FeatureExtractionOutput:
        """Extracts multi-scale intermediate feature maps and flattened patch tokens.

        Args:
            x: Input RGB image batch of shape (B, 3, H, W).

        Returns:
            FeatureExtractionOutput containing both intermediate feature maps and flattened patches.
        """
        self._validate_input_tensor(x)
        x = x.to(self._target_device)

        # 1. Stem: Conv1 -> BN -> ReLU -> MaxPool
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # 2. Layer 1 (64 channels)
        x = self.layer1(x)

        # 3. Layer 2 Feature Map (128 channels, H/8, W/8)
        feat_l2 = self.layer2(x)

        # 4. Layer 3 Feature Map (256 channels, H/16, W/16)
        feat_l3 = self.layer3(feat_l2)

        # 5. Bilinear Spatial Alignment: Upsample Layer3 to Layer2 spatial resolution
        target_spatial_size = feat_l2.shape[2:]  # (H_l2, W_l2), e.g. (32, 32)
        feat_l3_upsampled = F.interpolate(
            feat_l3,
            size=target_spatial_size,
            mode="bilinear",
            align_corners=False,
        )

        # 6. Channel Concatenation: 128 + 256 = 384
        feat_combined = torch.cat([feat_l2, feat_l3_upsampled], dim=1)

        # 7. Spatial Flattening into Patch Tokens: (B, 384, H, W) -> (B, H*W, 384)
        b, c, h, w = feat_combined.shape
        feat_patches = feat_combined.permute(0, 2, 3, 1).reshape(b, h * w, c)

        return FeatureExtractionOutput(
            patches=feat_patches,
            feature_map=feat_combined,
            layer2_features=feat_l2,
            layer3_features=feat_l3,
            layer3_upsampled=feat_l3_upsampled,
            spatial_resolution=(h, w),
            feature_dim=c,
        )

    # Public convenience alias for forward_detailed
    extract = forward_detailed

