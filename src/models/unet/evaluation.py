"""VisionInspect AI - Supervised U-Net Evaluation & Validation Threshold Calibration.

Provides:
- Validation-only probability threshold sweep (`sweep_validation_thresholds`) to maximize
  micro Dice while rejecting collapsed all-background thresholds.
- Category-isolated split evaluation (`evaluate_split`) reporting micro Dice/IoU, Precision,
  Recall, F1, Pixel AUROC, Pixel AP, defective-only foreground Dice, normal FP %, and collapse flags.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch

from .architecture import ResNet18UNet
from .config import (
    DEFAULT_UNET_REPORTS_DIR,
    CalibratedThresholdError,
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


@dataclass(frozen=True)
class CalibratedThresholdResult:
    """Validated category-specific operating threshold loaded from validation artifacts."""

    category: str
    threshold: float
    threshold_source: str
    validation_metrics_path: str
    threshold_sweep_path: str
    validation_metrics_sha256: str
    threshold_sweep_sha256: str
    sweep_best_micro_dice: float
    checkpoint_sha256: Optional[str] = None
    manifest_sha256: Optional[str] = None


def _compute_sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def _validate_threshold_numeric(value: Any, *, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise CalibratedThresholdError(
            f"{label} must be a numeric finite threshold in [0.0, 1.0], got {value!r} ({type(value).__name__})."
        )
    fval = float(value)
    if not math.isfinite(fval):
        raise CalibratedThresholdError(f"{label} must be finite, got {value!r}.")
    if not (0.0 <= fval <= 1.0):
        raise CalibratedThresholdError(f"{label} must lie within [0.0, 1.0], got {fval}.")
    return fval


def _load_json_dict(path: Path, *, artifact_label: str) -> Dict[str, Any]:
    if not path.is_file():
        raise CalibratedThresholdError(
            f"Missing calibrated {artifact_label} artifact: '{path}'."
        )
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise CalibratedThresholdError(
            f"Malformed calibrated {artifact_label} JSON at '{path}': {e}"
        ) from e
    if not isinstance(parsed, dict):
        raise CalibratedThresholdError(
            f"Calibrated {artifact_label} at '{path}' must be a JSON object, got {type(parsed).__name__}."
        )
    return parsed


def load_calibrated_threshold(
    category: str,
    *,
    reports_dir: Optional[Union[str, Path]] = None,
    validation_metrics_path: Optional[Union[str, Path]] = None,
    threshold_sweep_path: Optional[Union[str, Path]] = None,
) -> CalibratedThresholdResult:
    """Loads and cross-checks a category-specific calibrated threshold from validation reports.

    Reads `validation_metrics.json` and cross-checks against `threshold_sweep.json`.
    Raises `CalibratedThresholdError` on missing, malformed, mismatched, or contradictory data,
    and never falls back to 0.50.
    """
    norm_cat = validate_category(category)
    base_dir = Path(reports_dir) if reports_dir is not None else DEFAULT_UNET_REPORTS_DIR
    val_path = (
        Path(validation_metrics_path)
        if validation_metrics_path is not None
        else (base_dir / norm_cat / "validation_metrics.json")
    )
    sweep_path = (
        Path(threshold_sweep_path)
        if threshold_sweep_path is not None
        else (base_dir / norm_cat / "threshold_sweep.json")
    )

    val_data = _load_json_dict(val_path, artifact_label="validation_metrics.json")
    sweep_data = _load_json_dict(sweep_path, artifact_label="threshold_sweep.json")

    # 1. Validate category identity in both artifacts
    for label, obj, p in (
        ("validation_metrics.json", val_data, val_path),
        ("threshold_sweep.json", sweep_data, sweep_path),
    ):
        raw_cat = obj.get("category")
        if not isinstance(raw_cat, str) or raw_cat.strip().lower() != norm_cat:
            raise CalibratedThresholdError(
                f"Category mismatch in {label} ('{p}'): expected '{norm_cat}', got {raw_cat!r}."
            )
        raw_split = obj.get("split_name")
        if not isinstance(raw_split, str) or raw_split.strip().lower() != "val":
            raise CalibratedThresholdError(
                f"Invalid split_name in {label} ('{p}'): expected 'val', got {raw_split!r}."
            )

    # 2. Validate thresholds in validation_metrics.json and threshold_sweep.json
    val_top_thresh = _validate_threshold_numeric(
        val_data.get("threshold"), label=f"{norm_cat} validation_metrics.threshold"
    )
    metrics_obj = val_data.get("metrics")
    if not isinstance(metrics_obj, dict):
        raise CalibratedThresholdError(
            f"validation_metrics.json ('{val_path}') missing 'metrics' object."
        )
    if "threshold" in metrics_obj:
        val_inner_thresh = _validate_threshold_numeric(
            metrics_obj.get("threshold"), label=f"{norm_cat} validation_metrics.metrics.threshold"
        )
        if abs(val_inner_thresh - val_top_thresh) > 1e-9:
            raise CalibratedThresholdError(
                f"Internal threshold mismatch in '{val_path}': top={val_top_thresh}, metrics={val_inner_thresh}."
            )

    sweep_best_thresh = _validate_threshold_numeric(
        sweep_data.get("best_threshold"), label=f"{norm_cat} threshold_sweep.best_threshold"
    )
    if abs(val_top_thresh - sweep_best_thresh) > 1e-9:
        raise CalibratedThresholdError(
            f"Threshold contradiction for '{norm_cat}': validation_metrics.json={val_top_thresh} "
            f"!= threshold_sweep.json={sweep_best_thresh}."
        )

    # 3. Validate sweep candidates consistency and non-collapse
    candidates = sweep_data.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise CalibratedThresholdError(
            f"threshold_sweep.json ('{sweep_path}') missing non-empty 'candidates' list."
        )

    best_micro_dice_raw = sweep_data.get("best_micro_dice")
    if isinstance(best_micro_dice_raw, bool) or not isinstance(best_micro_dice_raw, (int, float)):
        raise CalibratedThresholdError(
            f"Invalid best_micro_dice in '{sweep_path}': {best_micro_dice_raw!r}."
        )
    best_micro_dice = float(best_micro_dice_raw)
    if not math.isfinite(best_micro_dice) or not (0.0 <= best_micro_dice <= 1.0):
        raise CalibratedThresholdError(
            f"Out-of-range best_micro_dice in '{sweep_path}': {best_micro_dice!r}."
        )

    matching_cands = []
    for c in candidates:
        if not isinstance(c, dict):
            raise CalibratedThresholdError(f"Invalid candidate entry in '{sweep_path}': {c!r}")
        c_thresh = _validate_threshold_numeric(
            c.get("threshold"), label=f"{norm_cat} threshold_sweep.candidate.threshold"
        )
        if abs(c_thresh - sweep_best_thresh) <= 1e-9:
            matching_cands.append(c)

    if not matching_cands:
        raise CalibratedThresholdError(
            f"Selected threshold {sweep_best_thresh} not found in candidates of '{sweep_path}'."
        )
    matched = matching_cands[0]
    if matched.get("all_background_collapse") is True:
        raise CalibratedThresholdError(
            f"Selected threshold {sweep_best_thresh} in '{sweep_path}' is flagged all_background_collapse=True."
        )
    cand_dice = matched.get("micro_dice")
    if (
        isinstance(cand_dice, bool)
        or not isinstance(cand_dice, (int, float))
        or not math.isfinite(float(cand_dice))
        or abs(float(cand_dice) - best_micro_dice) > 1e-6
    ):
        raise CalibratedThresholdError(
            f"Candidate micro_dice ({cand_dice!r}) contradicts best_micro_dice ({best_micro_dice}) in '{sweep_path}'."
        )

    val_micro_dice = metrics_obj.get("micro_dice")
    if (
        isinstance(val_micro_dice, bool)
        or not isinstance(val_micro_dice, (int, float))
        or not math.isfinite(float(val_micro_dice))
        or abs(float(val_micro_dice) - best_micro_dice) > 1e-6
    ):
        raise CalibratedThresholdError(
            f"Metric contradiction for '{norm_cat}': validation_metrics.micro_dice ({val_micro_dice!r}) "
            f"!= threshold_sweep.best_micro_dice ({best_micro_dice})."
        )

    return CalibratedThresholdResult(
        category=norm_cat,
        threshold=val_top_thresh,
        threshold_source=f"calibrated:{val_path.as_posix()}",
        validation_metrics_path=val_path.as_posix(),
        threshold_sweep_path=sweep_path.as_posix(),
        validation_metrics_sha256=_compute_sha256_file(val_path),
        threshold_sweep_sha256=_compute_sha256_file(sweep_path),
        sweep_best_micro_dice=best_micro_dice,
        checkpoint_sha256=val_data.get("checkpoint_sha256"),
        manifest_sha256=val_data.get("manifest_sha256"),
    )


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
