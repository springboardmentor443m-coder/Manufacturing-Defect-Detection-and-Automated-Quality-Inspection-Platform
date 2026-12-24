"""VisionInspect AI - Category-Isolated U-Net Trainer & Safe Checkpoint Management.

Provides:
- Atomic checkpoint serialization and `weights_only=True` deserialization with strict
  category isolation and architecture compatibility validation.
- Deterministic multi-layer seeding (Python, NumPy, PyTorch, DataLoader generators).
- Differential learning rates (`encoder_lr`, `decoder_lr`), AdamW, gradient clipping,
  scheduler support, early stopping, NaN/Inf detection, and collapse-aware checkpoint selection.
"""

from __future__ import annotations

import datetime
import hashlib
import logging
import math
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .architecture import ResNet18UNet
from .config import (
    APPROVED_CATEGORIES,
    UNET_CHECKPOINT_SCHEMA_VERSION,
    CategoryMismatchError,
    InvalidCheckpointError,
    NormalizationConfig,
    TrainingConfig,
    TrainingNumericalError,
    UNetModelConfig,
    validate_category,
)
from .dataset import UNetCategoryDataModule
from .losses import BCEWithDiceLoss
from .metrics import SegmentationMetricTracker, SegmentationMetricsResult

logger = logging.getLogger(__name__)


def set_reproducible_seed(seed: int) -> None:
    """Sets deterministic random seeds across Python, NumPy, and PyTorch."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_checkpoint_sha256(path: Union[str, Path]) -> str:
    """Computes SHA-256 hex digest of a saved checkpoint file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {p}")
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def save_unet_checkpoint(
    model: ResNet18UNet,
    path: Union[str, Path],
    *,
    epoch: int,
    best_val_metric: float,
    val_threshold: Optional[float] = None,
    seed: int = 42,
    training_config: Optional[TrainingConfig] = None,
    train_manifest_sha256: str = "",
    val_manifest_sha256: str = "",
    optimizer: Optional[torch.optim.Optimizer] = None,
    save_optimizer_state: bool = False,
) -> Path:
    """Atomically saves a category-isolated ResNet18UNet checkpoint with full provenance metadata."""
    if not isinstance(model, ResNet18UNet):
        raise TypeError(f"Expected ResNet18UNet, got {type(model).__name__}")
    if not math.isfinite(float(best_val_metric)):
        raise InvalidCheckpointError(f"best_val_metric must be finite, got {best_val_metric}")

    target_path = Path(path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    cpu_state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    payload: Dict[str, Any] = {
        "schema_version": UNET_CHECKPOINT_SCHEMA_VERSION,
        "model_type": "ResNet18UNet",
        "category": model.category,
        "architecture_config": model.config.to_dict(),
        "input_size": list(model.config.input_size),
        "normalization": {
            "mean": list(model.config.normalization.mean),
            "std": list(model.config.normalization.std),
        },
        "model_state_dict": cpu_state_dict,
        "epoch": int(epoch),
        "best_val_metric": float(best_val_metric),
        "val_threshold": float(val_threshold) if val_threshold is not None else None,
        "seed": int(seed),
        "training_config": training_config.to_dict() if training_config is not None else None,
        "train_manifest_sha256": str(train_manifest_sha256),
        "val_manifest_sha256": str(val_manifest_sha256),
        "saved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }

    if save_optimizer_state and optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    temp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    try:
        torch.save(payload, temp_path)
        temp_path.replace(target_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    logger.info("Saved ResNet18UNet[%s] checkpoint (epoch=%d) to %s", model.category, epoch, target_path)
    return target_path


@dataclass(frozen=True)
class LoadedUNetCheckpoint:
    """Restored category-specific ResNet18UNet model paired with verified checkpoint metadata."""

    model: ResNet18UNet
    metadata: Dict[str, Any]
    checkpoint_sha256: str
    pretrained_initialization: bool = False
    checkpoint_weights_loaded: bool = True


def load_unet_checkpoint(
    path: Union[str, Path],
    *,
    expected_category: Optional[str] = None,
    device: Optional[Union[str, torch.device]] = None,
) -> LoadedUNetCheckpoint:
    """Securely loads and validates a saved ResNet18UNet checkpoint (`weights_only=True`)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"U-Net checkpoint file not found: {p}")

    norm_expected = validate_category(expected_category) if expected_category is not None else None

    try:
        payload = torch.load(p, map_location="cpu", weights_only=True)
    except Exception as e:
        raise InvalidCheckpointError(f"Failed to securely load checkpoint '{p}': {e}") from e

    if not isinstance(payload, dict):
        raise InvalidCheckpointError(f"Checkpoint '{p}' payload must be a dict, got {type(payload).__name__}")

    required_keys = (
        "schema_version",
        "model_type",
        "category",
        "architecture_config",
        "input_size",
        "normalization",
        "model_state_dict",
        "epoch",
        "best_val_metric",
        "seed",
        "saved_at_utc",
    )
    missing = [k for k in required_keys if k not in payload]
    if missing:
        raise InvalidCheckpointError(f"Checkpoint '{p}' is missing required metadata fields: {missing}")

    if payload["model_type"] != "ResNet18UNet":
        raise InvalidCheckpointError(
            f"Incompatible model_type in '{p}': expected 'ResNet18UNet', got {payload['model_type']!r}"
        )

    ckpt_cat_raw = payload["category"]
    if not isinstance(ckpt_cat_raw, str) or ckpt_cat_raw.strip().lower() not in APPROVED_CATEGORIES:
        raise InvalidCheckpointError(f"Invalid category '{ckpt_cat_raw}' in checkpoint '{p}'.")
    ckpt_cat = ckpt_cat_raw.strip().lower()

    if norm_expected is not None and ckpt_cat != norm_expected:
        raise CategoryMismatchError(
            f"Category mismatch loading '{p}': expected '{norm_expected}', checkpoint belongs to '{ckpt_cat}'."
        )

    arch_raw = payload["architecture_config"]
    if not isinstance(arch_raw, dict):
        raise InvalidCheckpointError(f"Invalid 'architecture_config' in '{p}'.")

    norm_dict = payload["normalization"]
    norm_cfg = NormalizationConfig(
        mean=tuple(float(v) for v in norm_dict["mean"]),
        std=tuple(float(v) for v in norm_dict["std"]),
    )

    # Reconstruct model structurally without requiring local ResNet18 file if weights come from checkpoint
    try:
        model_cfg = UNetModelConfig(
            category=ckpt_cat,
            encoder_name=str(arch_raw.get("encoder_name", "resnet18")),
            pretrained=False,
            freeze_encoder=bool(arch_raw.get("freeze_encoder", False)),
            in_channels=int(arch_raw.get("in_channels", 3)),
            out_classes=int(arch_raw.get("out_classes", 1)),
            input_size=tuple(int(v) for v in arch_raw.get("input_size", payload["input_size"])),
            decoder_channels=tuple(int(v) for v in arch_raw.get("decoder_channels", (256, 128, 64, 64, 32))),
            normalization=norm_cfg,
        )
    except Exception as e:
        raise InvalidCheckpointError(f"Invalid architecture configuration in '{p}': {e}") from e

    state_dict = payload["model_state_dict"]
    if not isinstance(state_dict, dict) or not state_dict:
        raise InvalidCheckpointError(f"Checkpoint '{p}' contains invalid or empty 'model_state_dict'.")

    model = ResNet18UNet(config=model_cfg, device=device)
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as e:
        raise InvalidCheckpointError(f"State dictionary incompatible with ResNet18UNet in '{p}': {e}") from e

    ckpt_sha = compute_checkpoint_sha256(p)
    orig_pretrained = bool(arch_raw.get("pretrained", False))
    model._mark_checkpoint_loaded(
        pretrained_initialization=orig_pretrained,
        checkpoint_sha256=ckpt_sha,
    )

    metadata = {k: v for k, v in payload.items() if k not in ("model_state_dict", "optimizer_state_dict")}
    metadata["has_optimizer_state_dict"] = "optimizer_state_dict" in payload
    metadata["has_optimizer_state"] = "optimizer_state_dict" in payload
    metadata["pretrained_initialization"] = orig_pretrained
    metadata["checkpoint_weights_loaded"] = True
    metadata["weight_status"] = model.weight_status.value

    return LoadedUNetCheckpoint(
        model=model,
        metadata=metadata,
        checkpoint_sha256=ckpt_sha,
        pretrained_initialization=orig_pretrained,
        checkpoint_weights_loaded=True,
    )


@dataclass
class EpochHistoryEntry:
    """Single-epoch training and validation diagnostics."""

    epoch: int
    train_loss: float
    train_bce_loss: float
    train_dice_loss: float
    val_loss: float
    val_bce_loss: float
    val_dice_loss: float
    val_micro_dice: float
    val_micro_iou: float
    val_defect_mean_dice: Optional[float]
    val_normal_fp_area_pct: float
    val_collapse: bool
    encoder_lr: float
    decoder_lr: float
    epoch_seconds: float


@dataclass
class TrainingResult:
    """Complete summary produced after running UNetTrainer.fit()."""

    category: str
    best_epoch: int
    best_val_metric: float
    selection_metric: str
    stopped_early: bool
    best_checkpoint_path: str
    best_checkpoint_sha256: str
    total_epochs_run: int
    total_seconds: float
    seed: int
    history: List[EpochHistoryEntry] = field(default_factory=list)


class UNetTrainer:
    """Category-isolated trainer for supervised ResNet18UNet defect segmentation."""

    def __init__(
        self,
        model: ResNet18UNet,
        config: TrainingConfig,
        *,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        if not isinstance(model, ResNet18UNet):
            raise TypeError(f"Expected ResNet18UNet, got {type(model).__name__}")
        if model.category != config.category:
            raise CategoryMismatchError(
                f"Trainer category mismatch: model is '{model.category}', config is '{config.category}'."
            )

        self.model = model
        self.config = config
        self.device = torch.device(device) if device is not None else model.device
        self.model.to(self.device)
        self.criterion = BCEWithDiceLoss(config.loss_config)
        self.optimizer = self._build_optimizer()
        self.scheduler = self._build_scheduler()

    def _build_optimizer(self) -> torch.optim.Optimizer:
        enc_params = [p for p in self.model.encoder_parameters() if p.requires_grad]
        dec_params = [p for p in self.model.decoder_parameters() if p.requires_grad]

        param_groups: List[Dict[str, Any]] = []
        if enc_params:
            param_groups.append({"params": enc_params, "lr": self.config.encoder_lr, "name": "encoder"})
        if dec_params:
            param_groups.append({"params": dec_params, "lr": self.config.decoder_lr, "name": "decoder"})
        if not param_groups:
            raise ValueError("Model has zero trainable parameters.")

        return torch.optim.AdamW(param_groups, weight_decay=self.config.weight_decay)

    def _build_scheduler(self) -> Optional[Any]:
        if self.config.scheduler_name == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer, T_max=self.config.max_epochs, eta_min=self.config.min_lr
            )
        if self.config.scheduler_name == "plateau":
            return torch.optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode="max", factor=0.5, patience=max(2, self.config.early_stopping_patience // 3)
            )
        return None

    def train_one_epoch(self, train_loader: Any) -> Tuple[float, float, float]:
        """Executes one deterministic training epoch and returns (total, bce, dice) mean losses."""
        self.model.train()
        total_sum = 0.0
        bce_sum = 0.0
        dice_sum = 0.0
        n_batches = 0

        for batch in train_loader:
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)

            if "category" in batch:
                for c in batch["category"]:
                    if str(c).strip().lower() != self.config.category:
                        raise CategoryMismatchError(
                            f"Cross-category sample '{c}' encountered in '{self.config.category}' training batch."
                        )

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(images)
            if not torch.isfinite(logits).all():
                raise TrainingNumericalError("Non-finite logits produced during training forward pass.")

            loss_out = self.criterion.forward_detailed(logits, masks)
            if not torch.isfinite(loss_out.total_loss):
                raise TrainingNumericalError("NaN or Inf loss encountered during training step.")

            loss_out.total_loss.backward()
            if self.config.grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config.grad_clip_norm)
            self.optimizer.step()

            total_sum += float(loss_out.total_loss.item())
            bce_sum += float(loss_out.bce_loss.item())
            dice_sum += float(loss_out.dice_loss.item())
            n_batches += 1

        if n_batches == 0:
            raise ValueError("Training DataLoader yielded zero batches.")

        return total_sum / n_batches, bce_sum / n_batches, dice_sum / n_batches

    @torch.no_grad()
    def validate_epoch(self, val_loader: Any) -> Tuple[float, float, float, SegmentationMetricsResult]:
        """Evaluates model on validation loader returning losses and full segmentation metrics."""
        self.model.eval()
        tracker = SegmentationMetricTracker(
            threshold=self.config.default_threshold,
            compute_ranking_metrics=False,
        )
        total_sum = 0.0
        bce_sum = 0.0
        dice_sum = 0.0
        n_batches = 0

        for batch in val_loader:
            images = batch["image"].to(self.device)
            masks = batch["mask"].to(self.device)

            if "category" in batch:
                for c in batch["category"]:
                    if str(c).strip().lower() != self.config.category:
                        raise CategoryMismatchError(
                            f"Cross-category sample '{c}' encountered in '{self.config.category}' validation batch."
                        )

            logits = self.model(images)
            if not torch.isfinite(logits).all():
                raise TrainingNumericalError("Non-finite logits produced during validation.")

            loss_out = self.criterion.forward_detailed(logits, masks)
            if not torch.isfinite(loss_out.total_loss):
                raise TrainingNumericalError("NaN or Inf validation loss encountered.")

            tracker.update(logits, masks, from_logits=True)
            total_sum += float(loss_out.total_loss.item())
            bce_sum += float(loss_out.bce_loss.item())
            dice_sum += float(loss_out.dice_loss.item())
            n_batches += 1

        if n_batches == 0:
            raise ValueError("Validation DataLoader yielded zero batches.")

        metrics = tracker.compute()
        if metrics.num_defective_images == 0:
            raise ValueError("Validation split contains 0 defective images; cannot select foreground checkpoint.")

        return total_sum / n_batches, bce_sum / n_batches, dice_sum / n_batches, metrics

    def _extract_selection_score(self, metrics: SegmentationMetricsResult) -> float:
        if self.config.selection_metric == "micro_dice":
            return metrics.micro_dice
        if self.config.selection_metric == "micro_iou":
            return metrics.micro_iou
        if self.config.selection_metric == "defect_mean_dice":
            return float(metrics.defect_mean_dice or 0.0)
        raise ValueError(f"Unsupported selection_metric: {self.config.selection_metric}")

    def fit(
        self,
        datamodule: UNetCategoryDataModule,
        checkpoint_path: Union[str, Path],
    ) -> TrainingResult:
        """Trains on datamodule train/val splits and atomically persists best validation checkpoint."""
        if datamodule.category != self.config.category:
            raise CategoryMismatchError(
                f"DataModule category '{datamodule.category}' mismatches trainer '{self.config.category}'."
            )

        set_reproducible_seed(self.config.seed)
        train_loader = datamodule.train_dataloader(shuffle=True)
        val_loader = datamodule.val_dataloader()

        ckpt_p = Path(checkpoint_path)
        t_start = time.perf_counter()
        best_score = -1.0
        best_epoch = 0
        best_non_collapsed_seen = False
        epochs_without_improve = 0
        stopped_early = False
        history: List[EpochHistoryEntry] = []

        for epoch in range(1, self.config.max_epochs + 1):
            ep_t0 = time.perf_counter()
            tr_loss, tr_bce, tr_dice = self.train_one_epoch(train_loader)
            va_loss, va_bce, va_dice, val_metrics = self.validate_epoch(val_loader)
            score = self._extract_selection_score(val_metrics)

            if self.scheduler is not None:
                if self.config.scheduler_name == "plateau":
                    self.scheduler.step(score)
                else:
                    self.scheduler.step()

            lrs = {g.get("name", str(i)): g["lr"] for i, g in enumerate(self.optimizer.param_groups)}
            history.append(
                EpochHistoryEntry(
                    epoch=epoch,
                    train_loss=tr_loss,
                    train_bce_loss=tr_bce,
                    train_dice_loss=tr_dice,
                    val_loss=va_loss,
                    val_bce_loss=va_bce,
                    val_dice_loss=va_dice,
                    val_micro_dice=val_metrics.micro_dice,
                    val_micro_iou=val_metrics.micro_iou,
                    val_defect_mean_dice=val_metrics.defect_mean_dice,
                    val_normal_fp_area_pct=val_metrics.normal_fp_area_pct,
                    val_collapse=val_metrics.all_background_collapse,
                    encoder_lr=float(lrs.get("encoder", self.config.encoder_lr)),
                    decoder_lr=float(lrs.get("decoder", self.config.decoder_lr)),
                    epoch_seconds=time.perf_counter() - ep_t0,
                )
            )

            # Prefer non-collapsed checkpoints over all-background collapses
            is_better = False
            if not val_metrics.all_background_collapse:
                if not best_non_collapsed_seen or score > best_score:
                    is_better = True
                    best_non_collapsed_seen = True
            elif not best_non_collapsed_seen and score > best_score:
                is_better = True

            if is_better:
                best_score = score
                best_epoch = epoch
                epochs_without_improve = 0
                save_unet_checkpoint(
                    self.model,
                    ckpt_p,
                    epoch=epoch,
                    best_val_metric=best_score,
                    val_threshold=self.config.default_threshold,
                    seed=self.config.seed,
                    training_config=self.config,
                    train_manifest_sha256=datamodule.train_manifest_sha256,
                    val_manifest_sha256=datamodule.val_manifest_sha256,
                    optimizer=self.optimizer,
                    save_optimizer_state=self.config.save_optimizer_state,
                )
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= self.config.early_stopping_patience:
                    stopped_early = True
                    break

        return TrainingResult(
            category=self.config.category,
            best_epoch=best_epoch,
            best_val_metric=best_score,
            selection_metric=self.config.selection_metric,
            stopped_early=stopped_early,
            best_checkpoint_path=str(ckpt_p),
            best_checkpoint_sha256=compute_checkpoint_sha256(ckpt_p),
            total_epochs_run=len(history),
            total_seconds=time.perf_counter() - t_start,
            seed=self.config.seed,
            history=history,
        )
