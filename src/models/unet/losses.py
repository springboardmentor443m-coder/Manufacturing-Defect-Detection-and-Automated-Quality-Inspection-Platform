"""VisionInspect AI - Supervised Segmentation Loss Functions.

Implements numerically stable composite loss combining Binary Cross-Entropy with Logits
and Soft Dice Loss for severe foreground/background class imbalance.

Key properties:
- SoftDiceLoss converts logits via sigmoid internally.
- Normal-only images/batches (all-zero targets) are explicitly retained and never ignored:
  false-positive probabilities on normal images directly incur Dice penalty without
  division by zero.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import InvalidInputTensorError, LossConfig


@dataclass(frozen=True)
class LossOutput:
    """Structured container breaking down composite segmentation loss components."""

    total_loss: torch.Tensor
    bce_loss: torch.Tensor
    dice_loss: torch.Tensor


def _validate_logits_and_targets(logits: torch.Tensor, targets: torch.Tensor) -> None:
    """Validates segmentation logits and binary ground-truth target tensors."""
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise InvalidInputTensorError("logits and targets must both be torch.Tensor instances.")

    if logits.dim() != 4 or targets.dim() != 4:
        raise InvalidInputTensorError(
            f"Expected 4D (B, 1, H, W) tensors, got logits={tuple(logits.shape)}, targets={tuple(targets.shape)}"
        )

    if logits.shape != targets.shape:
        raise InvalidInputTensorError(
            f"Shape mismatch between logits {tuple(logits.shape)} and targets {tuple(targets.shape)}"
        )

    if logits.shape[1] != 1:
        raise InvalidInputTensorError(
            f"Expected single-channel (B, 1, H, W) logits for binary segmentation, got {tuple(logits.shape)}"
        )

    if not logits.is_floating_point() or not targets.is_floating_point():
        raise InvalidInputTensorError(
            f"logits and targets must be floating-point tensors, got {logits.dtype} and {targets.dtype}"
        )

    if not torch.isfinite(logits).all():
        raise InvalidInputTensorError("Logits tensor contains NaN or Inf values.")

    if not torch.isfinite(targets).all():
        raise InvalidInputTensorError("Targets tensor contains NaN or Inf values.")

    # Verify targets are strictly binary {0.0, 1.0}
    if not torch.all((targets == 0.0) | (targets == 1.0)):
        raise InvalidInputTensorError("Targets tensor must contain strictly binary values in {0.0, 1.0}.")


class SoftDiceLoss(nn.Module):
    """Per-sample Soft Dice loss operating on raw logits with safe all-zero mask handling.

    For each sample b in batch B:
        p = sigmoid(logits[b])
        y = targets[b]
        dice_b = (2 * sum(p * y) + smooth) / (sum(p) + sum(y) + smooth)
        loss = mean_b(1.0 - dice_b)

    When a normal image has y == 0 everywhere:
        dice_b = smooth / (sum(p) + smooth)
    so false-positive probabilities (sum(p) > 0) drive dice_b < 1.0 and incur non-zero
    loss, while perfect background prediction (sum(p) -> 0) yields loss -> 0.0 cleanly.
    """

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        if smooth <= 0.0:
            raise ValueError(f"smooth must be strictly positive, got {smooth}")
        self.smooth = float(smooth)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        _validate_logits_and_targets(logits, targets)

        probs = torch.sigmoid(logits.to(torch.float32))
        t_f32 = targets.to(device=probs.device, dtype=torch.float32)

        # Flatten per sample: (B, H * W)
        b = probs.shape[0]
        probs_flat = probs.reshape(b, -1)
        targets_flat = t_f32.reshape(b, -1)

        intersection = (probs_flat * targets_flat).sum(dim=1)
        union_sum = probs_flat.sum(dim=1) + targets_flat.sum(dim=1)

        dice_scores = (2.0 * intersection + self.smooth) / (union_sum + self.smooth)
        return (1.0 - dice_scores).mean()


class BCEWithDiceLoss(nn.Module):
    """Composite binary segmentation loss: w_bce * BCEWithLogits + w_dice * SoftDice."""

    def __init__(self, config: Optional[LossConfig] = None) -> None:
        super().__init__()
        self.config = config or LossConfig()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = SoftDiceLoss(smooth=self.config.dice_smooth)

    def forward_detailed(self, logits: torch.Tensor, targets: torch.Tensor) -> LossOutput:
        """Computes composite loss and individual BCE / SoftDice components."""
        _validate_logits_and_targets(logits, targets)

        logits_f32 = logits.to(torch.float32)
        targets_f32 = targets.to(device=logits.device, dtype=torch.float32)

        bce_val = self.bce(logits_f32, targets_f32)
        dice_val = self.dice(logits_f32, targets_f32)
        total = self.config.bce_weight * bce_val + self.config.dice_weight * dice_val

        return LossOutput(
            total_loss=total,
            bce_loss=bce_val,
            dice_loss=dice_val,
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.forward_detailed(logits, targets).total_loss
