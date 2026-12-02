"""VisionInspect AI - Supervised U-Net Evaluation & Validation Threshold Calibration.

Provides:
- Validation-only probability threshold sweep (`sweep_validation_thresholds`) to maximize
  micro Dice while rejecting collapsed all-background thresholds.
- Category-isolated split evaluation (`evaluate_split`) reporting micro Dice/IoU, Precision,
  Recall, F1, Pixel AUROC, Pixel AP, defective-only foreground Dice, normal FP %, and collapse flags.
"""

from __future__ import annotations

import datetime
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from .architecture import ResNet18UNet
from .config import (
    CategoryMismatchError,
    EvaluationConfig,
    TrainingNumericalError,
    validate_category,
)
from .metrics import SegmentationMetricTracker, SegmentationMetricsResult

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ThresholdCandidateResult:
    """Evaluation summary for a single candidate probability threshold on validation data."""

    threshold: float
    micro_dice: float
    micro_iou: float
    pixel_precision: float
    pixel_recall: float
    defect_mean_dice: Optional[float]
    normal_fp_area_pct: float
    all_background_collapse: bool


@dataclass(frozen=True)
class ThresholdSweepResult:
    """Validation threshold sweep outcome selecting an operating probability threshold."""

    category: str
    split_name: str
    best_threshold: float
    best_micro_dice: float
    candidates: Tuple[ThresholdCandidateResult, ...]


@dataclass(frozen=True)
class UNetEvaluationReport:
    """Structured evaluation report for a single category U-Net split."""

    category: str
    split_name: str
    evaluated_at_utc: str
    eval_seconds: float
    threshold: float
    metrics: SegmentationMetricsResult
    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    manifest_sha256: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "category": self.category,
            "split_name": self.split_name,
            "evaluated_at_utc": self.evaluated_at_utc,
            "eval_seconds": self.eval_seconds,
            "threshold": self.threshold,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "manifest_sha256": self.manifest_sha256,
            "metrics": self.metrics.to_dict(),
        }

    def save_json(self, path: Union[str, Path]) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp_path = target.with_suffix(target.suffix + ".tmp")
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2)
            temp_path.replace(target)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise
        return target


class UNetEvaluator:
    """Evaluates category-isolated ResNet18UNet models on validation or held-out test splits."""

    def __init__(self, config: Optional[EvaluationConfig] = None) -> None:
        self.config = config or EvaluationConfig()

    @torch.no_grad()
    def _collect_probabilities(
        self,
        model: ResNet18UNet,
        dataloader: Any,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Runs inference once across dataloader, enforcing category isolation and finiteness."""
        model.eval()
        probs_batches: List[torch.Tensor] = []
        target_batches: List[torch.Tensor] = []

        for batch in dataloader:
            if "category" in batch:
                for c in batch["category"]:
                    if str(c).strip().lower() != model.category:
                        raise CategoryMismatchError(
                            f"Evaluation category mismatch: model='{model.category}', sample='{c}'."
                        )

            images = batch["image"].to(model.device)
            masks = batch["mask"].detach().cpu().to(torch.float32)
            logits = model(images)
            if not torch.isfinite(logits).all():
                raise TrainingNumericalError(f"Non-finite logits produced during evaluation of '{model.category}'.")

            probs = torch.sigmoid(logits.detach().cpu().to(torch.float32))
            probs_batches.append(probs)
            target_batches.append(masks)

        if not probs_batches:
            raise ValueError(f"Evaluation DataLoader for '{model.category}' yielded zero batches.")

        return probs_batches, target_batches

    @torch.no_grad()
    def sweep_validation_thresholds(
        self,
        model: ResNet18UNet,
        val_dataloader: Any,
        *,
        split_name: str = "val",
    ) -> ThresholdSweepResult:
        """Sweeps probability thresholds on validation data only to select optimal threshold."""
        if split_name.strip().lower() == "test":
            raise ValueError("Protocol violation: threshold selection must NEVER run on test data.")

        probs_batches, target_batches = self._collect_probabilities(model, val_dataloader)

        # Build deterministic threshold grid
        n_steps = int(round((self.config.threshold_max - self.config.threshold_min) / self.config.threshold_step))
        grid = [round(self.config.threshold_min + i * self.config.threshold_step, 4) for i in range(n_steps + 1)]
        grid = [t for t in grid if 0.0 < t < 1.0]

        candidates: List[ThresholdCandidateResult] = []
        best_threshold = self.config.default_threshold
        best_dice = -1.0
        best_non_collapsed = False

        for thresh in grid:
            tracker = SegmentationMetricTracker(
                threshold=thresh,
                compute_ranking_metrics=False,
                normal_fp_warning_threshold=self.config.normal_fp_warning_threshold,
            )
            for p_b, t_b in zip(probs_batches, target_batches):
                tracker.update(p_b, t_b, from_logits=False)
            res = tracker.compute()

            cand = ThresholdCandidateResult(
                threshold=thresh,
                micro_dice=res.micro_dice,
                micro_iou=res.micro_iou,
                pixel_precision=res.pixel_precision,
                pixel_recall=res.pixel_recall,
                defect_mean_dice=res.defect_mean_dice,
                normal_fp_area_pct=res.normal_fp_area_pct,
                all_background_collapse=res.all_background_collapse,
            )
            candidates.append(cand)

            if not res.all_background_collapse:
                if not best_non_collapsed or res.micro_dice > best_dice:
                    best_non_collapsed = True
                    best_dice = res.micro_dice
                    best_threshold = thresh
            elif not best_non_collapsed and res.micro_dice > best_dice:
                best_dice = res.micro_dice
                best_threshold = thresh

        return ThresholdSweepResult(
            category=model.category,
            split_name=split_name,
            best_threshold=float(best_threshold),
            best_micro_dice=float(best_dice),
            candidates=tuple(candidates),
        )

    @torch.no_grad()
    def evaluate_split(
        self,
        model: ResNet18UNet,
        dataloader: Any,
        *,
        threshold: Optional[float] = None,
        split_name: str = "val",
        checkpoint_path: Optional[Union[str, Path]] = None,
        checkpoint_sha256: Optional[str] = None,
        manifest_sha256: Optional[str] = None,
        compute_ranking_metrics: bool = True,
    ) -> UNetEvaluationReport:
        """Evaluates model on a split using a fixed probability threshold."""
        t0 = time.perf_counter()
        active_thresh = float(threshold if threshold is not None else self.config.default_threshold)
        probs_batches, target_batches = self._collect_probabilities(model, dataloader)

        tracker = SegmentationMetricTracker(
            threshold=active_thresh,
            compute_ranking_metrics=compute_ranking_metrics,
            normal_fp_warning_threshold=self.config.normal_fp_warning_threshold,
        )
        for p_b, t_b in zip(probs_batches, target_batches):
            tracker.update(p_b, t_b, from_logits=False)
        metrics = tracker.compute()

        return UNetEvaluationReport(
            category=model.category,
            split_name=split_name,
            evaluated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            eval_seconds=time.perf_counter() - t0,
            threshold=active_thresh,
            metrics=metrics,
            checkpoint_path=str(checkpoint_path) if checkpoint_path else None,
            checkpoint_sha256=checkpoint_sha256,
            manifest_sha256=manifest_sha256,
        )
