"""VisionInspect AI - Supervised Segmentation Metrics & Collapse Diagnostics.

Accumulates TP, FP, FN, TN consistently across batches to compute:
- Dataset-level micro Dice, micro IoU, pixel Precision, pixel Recall, pixel F1.
- Defective-image-only mean Dice / IoU.
- Normal-image false-positive pixel rate.
- Threshold-free Pixel AUROC and Pixel Average Precision (None when target has 1 class).
- Automated collapse, saturation, normal false-positive, and non-finite diagnostics.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import InvalidMetricInputError


@dataclass(frozen=True)
class SegmentationMetricsResult:
    """Comprehensive binary segmentation metrics and health diagnostics."""

    threshold: float
    num_images: int
    num_normal_images: int
    num_defective_images: int
    micro_dice: float
    micro_iou: float
    pixel_precision: float
    pixel_recall: float
    pixel_f1: float
    defect_mean_dice: Optional[float]
    defect_mean_iou: Optional[float]
    normal_fp_area_pct: float
    normal_fp_pixels: int
    normal_total_pixels: int
    pixel_auroc: Optional[float]
    pixel_ap: Optional[float]
    tp: int
    fp: int
    fn: int
    tn: int
    total_pixels: int
    pred_positive_pixels: int
    target_positive_pixels: int
    all_background_collapse: bool
    all_one_saturation: bool
    excessive_normal_fp: bool
    non_finite_detected: bool
    warnings: Tuple[str, ...] = ()

    def to_dict(self) -> Dict[str, Any]:
        """Converts metrics result into a JSON-serializable dictionary."""
        out = asdict(self)
        out["warnings"] = list(self.warnings)
        return out


class SegmentationMetricTracker:
    """Streaming accumulator for dataset-level, subset-level, and diagnostic segmentation metrics."""

    def __init__(
        self,
        threshold: float = 0.5,
        *,
        compute_ranking_metrics: bool = True,
        normal_fp_warning_threshold: float = 0.05,
    ) -> None:
        if not (0.0 < threshold < 1.0):
            raise ValueError(f"threshold must lie strictly in (0.0, 1.0), got {threshold}")
        self.threshold: float = float(threshold)
        self.compute_ranking_metrics: bool = bool(compute_ranking_metrics)
        self.normal_fp_warning_threshold: float = float(normal_fp_warning_threshold)
        self.reset()

    def reset(self) -> None:
        """Resets all accumulated counters."""
        self.tp: int = 0
        self.fp: int = 0
        self.fn: int = 0
        self.tn: int = 0
        self.num_images: int = 0
        self.num_normal_images: int = 0
        self.num_defective_images: int = 0
        self.zero_pred_on_defective_count: int = 0
        self.normal_fp_pixels: int = 0
        self.normal_total_pixels: int = 0
        self.defect_image_dices: List[float] = []
        self.defect_image_ious: List[float] = []
        self.non_finite_detected: bool = False
        self._flat_probs: List[np.ndarray] = []
        self._flat_targets: List[np.ndarray] = []

    @staticmethod
    def _validate_batch_inputs(
        probabilities: torch.Tensor,
        targets: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not isinstance(probabilities, torch.Tensor) or not isinstance(targets, torch.Tensor):
            raise InvalidMetricInputError("probabilities and targets must be torch.Tensor instances.")
        if probabilities.dim() != 4 or targets.dim() != 4 or probabilities.shape != targets.shape:
            raise InvalidMetricInputError(
                f"Expected matching 4D (B, 1, H, W) tensors, got probs={tuple(probabilities.shape)}, "
                f"targets={tuple(targets.shape)}"
            )
        if probabilities.shape[1] != 1:
            raise InvalidMetricInputError(f"Expected channel=1, got {probabilities.shape[1]}")
        if not torch.isfinite(probabilities).all():
            raise InvalidMetricInputError("probabilities tensor contains NaN or Inf values.")
        if not torch.isfinite(targets).all():
            raise InvalidMetricInputError("targets tensor contains NaN or Inf values.")
        if not torch.all((targets == 0.0) | (targets == 1.0)):
            raise InvalidMetricInputError("targets must contain strictly binary values in {0.0, 1.0}.")
        if probabilities.min().item() < -1e-6 or probabilities.max().item() > 1.0 + 1e-6:
            raise InvalidMetricInputError(
                f"probabilities must lie in [0.0, 1.0], got range "
                f"[{probabilities.min().item():.4f}, {probabilities.max().item():.4f}]."
            )
        return probabilities.detach().cpu().to(torch.float32), targets.detach().cpu().to(torch.float32)

    def update(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        *,
        from_logits: bool = True,
    ) -> None:
        """Accumulates batch predictions (logits or probabilities) against binary masks."""
        if not isinstance(predictions, torch.Tensor):
            raise InvalidMetricInputError("predictions must be a torch.Tensor.")
        if not torch.isfinite(predictions).all():
            self.non_finite_detected = True
            raise InvalidMetricInputError("predictions tensor contains NaN or Inf values.")

        probs = torch.sigmoid(predictions.detach().to(torch.float32)) if from_logits else predictions
        probs_cpu, targets_cpu = self._validate_batch_inputs(probs, targets)

        preds_bin = probs_cpu >= self.threshold
        targets_bin = targets_cpu > 0.5

        b = preds_bin.shape[0]
        preds_flat = preds_bin.reshape(b, -1)
        targets_flat = targets_bin.reshape(b, -1)

        tp_per_img = (preds_flat & targets_flat).sum(dim=1)
        fp_per_img = (preds_flat & ~targets_flat).sum(dim=1)
        fn_per_img = (~preds_flat & targets_flat).sum(dim=1)
        tn_per_img = (~preds_flat & ~targets_flat).sum(dim=1)

        self.tp += int(tp_per_img.sum().item())
        self.fp += int(fp_per_img.sum().item())
        self.fn += int(fn_per_img.sum().item())
        self.tn += int(tn_per_img.sum().item())
        self.num_images += b

        n_pixels_per_img = preds_flat.shape[1]
        for i in range(b):
            tp_i = int(tp_per_img[i].item())
            fp_i = int(fp_per_img[i].item())
            fn_i = int(fn_per_img[i].item())
            gt_fg_i = tp_i + fn_i
            pred_fg_i = tp_i + fp_i

            if gt_fg_i == 0:
                self.num_normal_images += 1
                self.normal_fp_pixels += fp_i
                self.normal_total_pixels += n_pixels_per_img
            else:
                self.num_defective_images += 1
                if pred_fg_i == 0:
                    self.zero_pred_on_defective_count += 1
                dice_denom = 2 * tp_i + fp_i + fn_i
                iou_denom = tp_i + fp_i + fn_i
                self.defect_image_dices.append((2.0 * tp_i / dice_denom) if dice_denom > 0 else 0.0)
                self.defect_image_ious.append((float(tp_i) / iou_denom) if iou_denom > 0 else 0.0)

        if self.compute_ranking_metrics:
            self._flat_probs.append(probs_cpu.numpy().reshape(-1))
            self._flat_targets.append(targets_bin.numpy().astype(np.uint8).reshape(-1))

    def compute(self) -> SegmentationMetricsResult:
        """Computes final aggregated metrics and diagnostic flags."""
        if self.num_images == 0:
            raise InvalidMetricInputError("Cannot compute segmentation metrics on 0 accumulated images.")

        total_pixels = self.tp + self.fp + self.fn + self.tn
        pred_pos = self.tp + self.fp
        target_pos = self.tp + self.fn

        # Dataset-level micro Dice / IoU / Precision / Recall / F1
        dice_denom = 2 * self.tp + self.fp + self.fn
        iou_denom = self.tp + self.fp + self.fn
        prec_denom = self.tp + self.fp
        rec_denom = self.tp + self.fn

        if dice_denom == 0:
            # Both targets and predictions are empty everywhere
            micro_dice = 1.0
            micro_iou = 1.0
            precision = 1.0
            recall = 1.0
            f1 = 1.0
        else:
            micro_dice = (2.0 * self.tp) / dice_denom
            micro_iou = float(self.tp) / iou_denom if iou_denom > 0 else 0.0
            precision = float(self.tp) / prec_denom if prec_denom > 0 else 0.0
            recall = float(self.tp) / rec_denom if rec_denom > 0 else 0.0
            f1 = micro_dice

        defect_mean_dice = float(np.mean(self.defect_image_dices)) if self.defect_image_dices else None
        defect_mean_iou = float(np.mean(self.defect_image_ious)) if self.defect_image_ious else None

        normal_fp_area_pct = (
            (self.normal_fp_pixels / self.normal_total_pixels) * 100.0
            if self.normal_total_pixels > 0
            else 0.0
        )

        # Ranking metrics (None when target contains only one pixel class)
        pixel_auroc: Optional[float] = None
        pixel_ap: Optional[float] = None
        if self.compute_ranking_metrics and self._flat_probs:
            all_probs = np.concatenate(self._flat_probs, axis=0)
            all_targets = np.concatenate(self._flat_targets, axis=0)
            if np.any(all_targets == 0) and np.any(all_targets == 1):
                pixel_auroc = float(roc_auc_score(all_targets, all_probs))
                pixel_ap = float(average_precision_score(all_targets, all_probs))

        # Diagnostic checks
        warnings: List[str] = []
        all_bg_collapse = False
        if self.num_defective_images > 0:
            zero_frac = self.zero_pred_on_defective_count / self.num_defective_images
            if pred_pos == 0 or zero_frac >= 0.90:
                all_bg_collapse = True
                warnings.append(
                    f"ALL_BACKGROUND_COLLAPSE: predicted 0 foreground pixels on "
                    f"{self.zero_pred_on_defective_count}/{self.num_defective_images} defective images."
                )

        all_one_saturation = False
        if total_pixels > 0 and (pred_pos / total_pixels) >= 0.80:
            all_one_saturation = True
            warnings.append(
                f"ALL_ONE_SATURATION: predicted foreground covers {(pred_pos / total_pixels) * 100.0:.2f}% of all pixels."
            )

        excessive_normal_fp = False
        if self.normal_total_pixels > 0 and (self.normal_fp_pixels / self.normal_total_pixels) > self.normal_fp_warning_threshold:
            excessive_normal_fp = True
            warnings.append(
                f"EXCESSIVE_NORMAL_FP: false-positive area on normal images is {normal_fp_area_pct:.2f}%."
            )

        return SegmentationMetricsResult(
            threshold=self.threshold,
            num_images=self.num_images,
            num_normal_images=self.num_normal_images,
            num_defective_images=self.num_defective_images,
            micro_dice=float(micro_dice),
            micro_iou=float(micro_iou),
            pixel_precision=float(precision),
            pixel_recall=float(recall),
            pixel_f1=float(f1),
            defect_mean_dice=defect_mean_dice,
            defect_mean_iou=defect_mean_iou,
            normal_fp_area_pct=float(normal_fp_area_pct),
            normal_fp_pixels=self.normal_fp_pixels,
            normal_total_pixels=self.normal_total_pixels,
            pixel_auroc=pixel_auroc,
            pixel_ap=pixel_ap,
            tp=self.tp,
            fp=self.fp,
            fn=self.fn,
            tn=self.tn,
            total_pixels=total_pixels,
            pred_positive_pixels=pred_pos,
            target_positive_pixels=target_pos,
            all_background_collapse=all_bg_collapse,
            all_one_saturation=all_one_saturation,
            excessive_normal_fp=excessive_normal_fp,
            non_finite_detected=self.non_finite_detected,
            warnings=tuple(warnings),
        )
