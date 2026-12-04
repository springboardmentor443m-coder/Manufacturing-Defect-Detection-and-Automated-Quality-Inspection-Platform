"""VisionInspect AI - Category-Isolated ResNet18 U-Net Architecture Module.

Implements an independent ResNet18-Encoder + Bilinear U-Net Decoder for 256x256
supervised pixel-level defect segmentation, returning raw segmentation logits (B, 1, 256, 256).

Key design guarantees:
- Independent encoder and decoder instance per category (zero weight sharing with PatchCore).
- Strict local pretrained checkpoint verification (weights_only=True, SHA-256 verification,
  no automated network downloads, zero silent fallback to random weights).
- Explicit encoder freeze/fine-tune control via UNetModelConfig.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, Union

import torch
import torch.nn as nn
import torchvision.models as models

from .config import (
    RESNET18_CHECKPOINT_NAME,
    RESNET18_CHECKPOINT_SHA256,
    InvalidInputTensorError,
    UNetModelConfig,
    UNetWeightsUnavailableError,
    WeightStatus,
    validate_category,
)

logger = logging.getLogger(__name__)


def _compute_file_sha256(path: Path) -> str:
    """Computes lowercase hex SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


class ConvBlock(nn.Module):
    """Double 3x3 Convolution -> BatchNorm2d -> ReLU block."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderBlock(nn.Module):
    """Bilinear upsampling followed by optional skip concatenation and double convolution."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.upsample(x)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                raise InvalidInputTensorError(
                    f"Decoder skip spatial mismatch: upsampled={tuple(x.shape)}, skip={tuple(skip.shape)}"
                )
            x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class ResNet18UNet(nn.Module):
    """Category-specific ResNet18-Encoder U-Net for binary defect segmentation.

    Architecture for expected input (B, 3, 256, 256):
        - Encoder:
            enc0 (conv1 + bn1 + relu): (B,  64, 128, 128)  [Skip 1]
            enc1 (maxpool + layer1):   (B,  64,  64,  64)  [Skip 2]
            enc2 (layer2):             (B, 128,  32,  32)  [Skip 3]
            enc3 (layer3):             (B, 256,  16,  16)  [Skip 4]
            enc4 (layer4 bottleneck):  (B, 512,   8,   8)
        - Decoder (default channels [256, 128, 64, 64, 32]):
            dec4 (512 + 256 -> 256):   (B, 256,  16,  16)
            dec3 (256 + 128 -> 128):   (B, 128,  32,  32)
            dec2 (128 +  64 ->  64):   (B,  64,  64,  64)
            dec1 ( 64 +  64 ->  64):   (B,  64, 128, 128)
            dec0 ( 64 +   0 ->  32):   (B,  32, 256, 256)
        - Head:
            Conv2d(32, 1, kernel_size=1) -> (B, 1, 256, 256) raw logits (NO sigmoid).
    """

    def __init__(
        self,
        category: Optional[str] = None,
        *,
        config: Optional[UNetModelConfig] = None,
        pretrained: Optional[bool] = None,
        freeze_encoder: Optional[bool] = None,
        checkpoint_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        super().__init__()

        if config is None:
            if category is None:
                raise ValueError("Either `category` or `config` must be supplied to ResNet18UNet.")
            config = UNetModelConfig(
                category=category,
                pretrained=True if pretrained is None else bool(pretrained),
                freeze_encoder=False if freeze_encoder is None else bool(freeze_encoder),
                checkpoint_path=str(checkpoint_path) if checkpoint_path is not None else None,
            )
        else:
            # Explicit overrides if passed alongside config
            overrides: Dict[str, Any] = {}
            if category is not None:
                norm_cat = validate_category(category)
                if norm_cat != config.category:
                    raise ValueError(
                        f"Category argument '{norm_cat}' mismatches config.category '{config.category}'"
                    )
            if pretrained is not None:
                overrides["pretrained"] = bool(pretrained)
            if freeze_encoder is not None:
                overrides["freeze_encoder"] = bool(freeze_encoder)
            if checkpoint_path is not None:
                overrides["checkpoint_path"] = str(checkpoint_path)
            if overrides:
                cfg_kwargs = {
                    "category": config.category,
                    "encoder_name": config.encoder_name,
                    "pretrained": overrides.get("pretrained", config.pretrained),
                    "freeze_encoder": overrides.get("freeze_encoder", config.freeze_encoder),
                    "checkpoint_path": overrides.get("checkpoint_path", config.checkpoint_path),
                    "expected_checkpoint_sha256": config.expected_checkpoint_sha256,
                    "in_channels": config.in_channels,
                    "out_classes": config.out_classes,
                    "input_size": config.input_size,
                    "decoder_channels": config.decoder_channels,
                    "normalization": config.normalization,
                }
                config = UNetModelConfig(**cfg_kwargs)

        self._config: UNetModelConfig = config
        self._category: str = config.category
        self._target_device: torch.device = (
            torch.device(device) if device is not None else torch.device("cpu")
        )
        self._weight_status: WeightStatus = WeightStatus.STRUCTURAL_UNINITIALIZED
        self._pretrained_initialization: bool = False
        self._checkpoint_weights_loaded: bool = False
        self._resolved_checkpoint_path: Optional[Path] = (
            Path(config.checkpoint_path) if config.checkpoint_path else None
        )
        self._checkpoint_sha256: Optional[str] = None
        self._loaded_checkpoint_sha256: Optional[str] = None

        # 1. Initialize independent ResNet18 backbone with strict governance
        backbone = self._build_backbone()

        # 2. Extract encoder stages (omit avgpool & fc)
        self.enc0 = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # (B, 64, H/2, W/2)
        self.pool = backbone.maxpool
        self.enc1 = backbone.layer1                                             # (B, 64, H/4, W/4)
        self.enc2 = backbone.layer2                                             # (B, 128, H/8, W/8)
        self.enc3 = backbone.layer3                                             # (B, 256, H/16, W/16)
        self.enc4 = backbone.layer4                                             # (B, 512, H/32, W/32)

        # 3. Build decoder stages matching decoder_channels = (256, 128, 64, 64, 32)
        c4, c3, c2, c1, c0 = config.decoder_channels
        self.dec4 = DecoderBlock(512, 256, c4)
        self.dec3 = DecoderBlock(c4, 128, c3)
        self.dec2 = DecoderBlock(c3, 64, c2)
        self.dec1 = DecoderBlock(c2, 64, c1)
        self.dec0 = DecoderBlock(c1, 0, c0)

        # 4. Raw-logit segmentation head (no sigmoid in forward)
        self.head = nn.Conv2d(c0, config.out_classes, kernel_size=1)

        # 5. Apply explicit encoder freeze policy
        self.set_encoder_frozen(config.freeze_encoder)

        # 6. Move to target device
        self.to(self._target_device)

        logger.info(
            "Initialized ResNet18UNet[%s] (weight_status=%s, freeze_encoder=%s, params=%d, device=%s)",
            self._category,
            self._weight_status.value,
            config.freeze_encoder,
            sum(p.numel() for p in self.parameters()),
            self._target_device,
        )

    def _resolve_checkpoint_path(self) -> Path:
        """Resolves local ResNet18 checkpoint path without network downloads."""
        if self._resolved_checkpoint_path is not None:
            return self._resolved_checkpoint_path
        hub_dir = Path(torch.hub.get_dir())
        return hub_dir / "checkpoints" / RESNET18_CHECKPOINT_NAME

    def _build_backbone(self) -> models.ResNet:
        """Constructs an independent ResNet18 backbone under strict checkpoint verification."""
        if not self._config.pretrained:
            logger.warning(
                "ResNet18UNet[%s] initialized structurally with weights=None (pretrained=False).",
                self._category,
            )
            self._weight_status = WeightStatus.STRUCTURAL_UNINITIALIZED
            return models.resnet18(weights=None)

        ckpt_path = self._resolve_checkpoint_path()
        if not ckpt_path.is_file():
            self._weight_status = WeightStatus.BLOCKED_MISSING_WEIGHTS
            raise UNetWeightsUnavailableError(
                f"Authorized ResNet18 checkpoint '{RESNET18_CHECKPOINT_NAME}' not found at '{ckpt_path}'. "
                "Network downloads are disabled; local verified checkpoint is required."
            )

        actual_sha = _compute_file_sha256(ckpt_path)
        expected_sha = self._config.expected_checkpoint_sha256.strip().lower()
        if actual_sha != expected_sha:
            self._weight_status = WeightStatus.BLOCKED_MISSING_WEIGHTS
            raise UNetWeightsUnavailableError(
                f"ResNet18 checkpoint SHA-256 mismatch at '{ckpt_path}'! "
                f"Expected '{expected_sha}', got '{actual_sha}'."
            )

        try:
            state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if not isinstance(state_dict, dict) or not state_dict:
                raise ValueError("Deserialized checkpoint must be a non-empty state_dict dict.")
            backbone = models.resnet18(weights=None)
            backbone.load_state_dict(state_dict, strict=True)
        except Exception as e:
            self._weight_status = WeightStatus.BLOCKED_MISSING_WEIGHTS
            raise UNetWeightsUnavailableError(
                f"Failed to load verified ResNet18 checkpoint from '{ckpt_path}': {e}"
            ) from e

        is_explicit = self._config.checkpoint_path is not None
        self._weight_status = (
            WeightStatus.PRETRAINED_OFFLINE if is_explicit else WeightStatus.PRETRAINED_CACHED
        )
        self._pretrained_initialization = True
        self._resolved_checkpoint_path = ckpt_path
        self._checkpoint_sha256 = actual_sha
        return backbone

    def _mark_checkpoint_loaded(
        self,
        *,
        pretrained_initialization: bool,
        checkpoint_sha256: str,
    ) -> None:
        """Records verified full checkpoint state restoration and original training provenance."""
        self._weight_status = WeightStatus.CHECKPOINT_LOADED
        self._checkpoint_weights_loaded = True
        self._pretrained_initialization = bool(pretrained_initialization)
        self._loaded_checkpoint_sha256 = str(checkpoint_sha256)

    def set_encoder_frozen(self, freeze: bool) -> None:
        """Sets requires_grad on encoder layers according to explicit policy."""
        for module in (self.enc0, self.enc1, self.enc2, self.enc3, self.enc4):
            for param in module.parameters():
                param.requires_grad = not freeze

    def encoder_parameters(self) -> Iterator[nn.Parameter]:
        """Yields all ResNet18 encoder parameters."""
        for module in (self.enc0, self.enc1, self.enc2, self.enc3, self.enc4):
            yield from module.parameters()

    def decoder_parameters(self) -> Iterator[nn.Parameter]:
        """Yields all U-Net decoder and segmentation head parameters."""
        for module in (self.dec4, self.dec3, self.dec2, self.dec1, self.dec0, self.head):
            yield from module.parameters()

    @property
    def category(self) -> str:
        return self._category

    @property
    def config(self) -> UNetModelConfig:
        return self._config

    @property
    def weight_status(self) -> WeightStatus:
        return self._weight_status

    @property
    def is_pretrained(self) -> bool:
        """True only when backbone was freshly initialized from verified pretrained weights."""
        return self._weight_status in (WeightStatus.PRETRAINED_CACHED, WeightStatus.PRETRAINED_OFFLINE)

    @property
    def pretrained_initialization(self) -> bool:
        """True if model (or restored checkpoint training) started from verified pretrained weights."""
        return self._pretrained_initialization

    @property
    def checkpoint_weights_loaded(self) -> bool:
        """True when complete trained weights were strictly restored from a saved checkpoint."""
        return self._checkpoint_weights_loaded

    @property
    def checkpoint_sha256(self) -> Optional[str]:
        return self._checkpoint_sha256

    @property
    def loaded_checkpoint_sha256(self) -> Optional[str]:
        return self._loaded_checkpoint_sha256

    @property
    def device(self) -> torch.device:
        return self._target_device

    def parameter_summary(self) -> Dict[str, int]:
        """Returns exact parameter breakdown across encoder, decoder/head, and trainable flags."""
        enc_total = sum(p.numel() for p in self.encoder_parameters())
        dec_total = sum(p.numel() for p in self.decoder_parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total_parameters": enc_total + dec_total,
            "encoder_parameters": enc_total,
            "decoder_and_head_parameters": dec_total,
            "trainable_parameters": trainable,
        }

    def _validate_input(self, x: torch.Tensor) -> None:
        """Validates tensor rank, channel count, spatial resolution, dtype, and finiteness."""
        if not isinstance(x, torch.Tensor):
            raise InvalidInputTensorError(f"Expected torch.Tensor input, got {type(x).__name__}")

        if x.dim() != 4:
            raise InvalidInputTensorError(
                f"Expected 4D input tensor (B, C, H, W), got {x.dim()}D with shape {tuple(x.shape)}"
            )

        b, c, h, w = x.shape
        if b < 1:
            raise InvalidInputTensorError(f"Batch size must be >= 1, got {b}")

        if c != self._config.in_channels:
            raise InvalidInputTensorError(
                f"Expected {self._config.in_channels} RGB channels, got {c} in shape {tuple(x.shape)}"
            )

        exp_w, exp_h = self._config.input_size
        if (w, h) != (exp_w, exp_h):
            raise InvalidInputTensorError(
                f"Expected spatial size ({exp_h}x{exp_w}), got ({h}x{w}) in shape {tuple(x.shape)}"
            )

        if not x.is_floating_point():
            raise InvalidInputTensorError(f"Input tensor must be floating point, got {x.dtype}")

        if not torch.isfinite(x).all():
            raise InvalidInputTensorError("Input tensor contains NaN or Inf values.")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Computes raw pixel-level segmentation logits of shape (B, 1, H, W)."""
        self._validate_input(x)
        x = x.to(self._target_device)

        s0 = self.enc0(x)                 # (B,  64, 128, 128)
        s1 = self.enc1(self.pool(s0))     # (B,  64,  64,  64)
        s2 = self.enc2(s1)                # (B, 128,  32,  32)
        s3 = self.enc3(s2)                # (B, 256,  16,  16)
        b = self.enc4(s3)                 # (B, 512,   8,   8)

        d4 = self.dec4(b, s3)             # (B, 256,  16,  16)
        d3 = self.dec3(d4, s2)            # (B, 128,  32,  32)
        d2 = self.dec2(d3, s1)            # (B,  64,  64,  64)
        d1 = self.dec1(d2, s0)            # (B,  64, 128, 128)
        d0 = self.dec0(d1)                # (B,  32, 256, 256)

        return self.head(d0)              # (B,   1, 256, 256) raw logits
