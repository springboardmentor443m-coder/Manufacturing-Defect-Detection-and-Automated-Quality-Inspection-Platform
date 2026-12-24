"""VisionInspect AI - Leakage-Safe Protocol B Comparative Evaluation Harness.

Evaluates category-isolated PatchCore and U-Net models side-by-side on an
explicitly authorized dataset split without mixing score spaces or accessing
unauthorized test splits automatically.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import platform
import subprocess
import time
import tracemalloc
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy
import sklearn
import torch
import torchvision

from src.dataset.manifest import ManifestRecord
from src.models.patchcore.calibration import CalibrationResult, CategoryThreshold
from src.models.patchcore.evaluation import (
    compute_aupro,
    compute_image_auroc,
    compute_pixel_ap,
    compute_pixel_auroc,
)
from src.models.patchcore.model import APPROVED_CATEGORIES, PatchCoreModel
from src.models.unet.evaluation import SegmentationMetricTracker
from src.models.unet.inference import UNetSegmentor
from src.preprocessing.mask_processor import MaskPreprocessConfig, MaskProcessor
from src.preprocessing.preprocessor import ImagePreprocessConfig, ImagePreprocessor

logger = logging.getLogger(__name__)

EVALUATION_CODE_VERSION: str = "1.0.0"


class UnauthorizedSplitError(PermissionError):
    """Raised when attempting to access or evaluate an un-authorized dataset split."""


@dataclass(frozen=True)
class ComparativeEvaluationConfig:
    """Configuration enforcing explicit split authorization and consistent metric parameters."""

    authorized_split: str
    allow_test_split: bool = False
    expected_protocol: str = "protocol_b_supervised_unet"
    aupro_max_fpr: float = 0.30
    aupro_num_thresholds: int = 1000
    seed: int = 42
    target_size: Tuple[int, int] = (256, 256)

    def __post_init__(self) -> None:
        if not isinstance(self.authorized_split, str) or not self.authorized_split.strip():
            raise ValueError("authorized_split must be a non-empty string (e.g., 'val').")
        norm_split = self.authorized_split.strip().lower()
        if norm_split not in ("train", "val", "test"):
            raise ValueError(f"Unsupported authorized_split '{self.authorized_split}'.")
        if norm_split == "test" and not self.allow_test_split:
            raise UnauthorizedSplitError(
                "Refusing to configure evaluation for 'test' split without explicit allow_test_split=True."
            )
        if not (0.0 < float(self.aupro_max_fpr) <= 1.0):
            raise ValueError(f"aupro_max_fpr must lie in (0, 1], got {self.aupro_max_fpr}")
        if int(self.aupro_num_thresholds) < 10:
            raise ValueError(f"aupro_num_thresholds must be >= 10, got {self.aupro_num_thresholds}")


@dataclass(frozen=True)
class PatchCoreCategoryBenchmark:
    """Per-category PatchCore metrics and provenance for comparative reporting."""

    category: str
    num_samples: int
    num_normal: int
    num_anomalous: int
    image_auroc: Optional[float]
    pixel_auroc: Optional[float]
    pixel_ap: Optional[float]
    aupro: Optional[float]
    scoring_strategy: str
    image_threshold: Optional[float]
    image_threshold_source: Optional[str]
    image_precision: Optional[float]
    image_recall: Optional[float]
    image_f1: Optional[float]
    image_normal_fpr: Optional[float]
    image_tp: Optional[int]
    image_fp: Optional[int]
    image_fn: Optional[int]
    image_tn: Optional[int]
    image_scores_min: float
    image_scores_max: float
    image_scores_mean: float
    image_scores_std: float
    eval_time_seconds: float
    model_checkpoint_sha256: Optional[str]
    memory_bank_sha256: Optional[str]
    calibration_artifact_sha256: Optional[str]


@dataclass(frozen=True)
class UNetCategoryBenchmark:
    """Per-category U-Net metrics and provenance for comparative reporting."""

    category: str
    num_samples: int
    num_normal: int
    num_anomalous: int
    pixel_auroc: Optional[float]
    pixel_ap: Optional[float]
    aupro: Optional[float]
    image_auroc: Optional[float]
    image_score_rule: str
    threshold: float
    threshold_source: str
    micro_dice: float
    micro_iou: float
    pixel_precision: float
    pixel_recall: float
    pixel_f1: float
    defect_mean_dice: Optional[float]
    defect_mean_iou: Optional[float]
    normal_fp_area_pct: float
    all_background_collapse: bool
    all_one_saturation: bool
    excessive_normal_fp: bool
    non_finite_detected: bool
    warnings: Tuple[str, ...]
    eval_time_seconds: float
    model_checkpoint_sha256: Optional[str]
    validation_metrics_sha256: Optional[str]
    threshold_sweep_sha256: Optional[str]


@dataclass(frozen=True)
class CategoryComparativeResult:
    """Side-by-side category report separating shared comparable metrics from model-specific metrics."""

    category: str
    num_samples: int
    num_normal: int
    num_anomalous: int
    directly_comparable: Dict[str, Any]
    patchcore: PatchCoreCategoryBenchmark
    unet: UNetCategoryBenchmark


@dataclass
class ComparativeEvaluationReport:
    """Multi-category comparative report with per-category and 3-category macro averages."""

    evaluation_name: str
    protocol: str
    split_name: str
    evaluated_at_utc: str
    total_samples: int
    total_normal: int
    total_anomalous: int
    macro_averages: Dict[str, Any]
    categories: Dict[str, CategoryComparativeResult] = field(default_factory=dict)
    reproducibility: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "evaluation_name": self.evaluation_name,
            "protocol": self.protocol,
            "split_name": self.split_name,
            "evaluated_at_utc": self.evaluated_at_utc,
            "total_samples": self.total_samples,
            "total_normal": self.total_normal,
            "total_anomalous": self.total_anomalous,
            "macro_averages": self.macro_averages,
            "categories": {
                cat: {
                    "category": res.category,
                    "num_samples": res.num_samples,
                    "num_normal": res.num_normal,
                    "num_anomalous": res.num_anomalous,
                    "directly_comparable": res.directly_comparable,
                    "patchcore": asdict(res.patchcore),
                    "unet": {**asdict(res.unet), "warnings": list(res.unet.warnings)},
                }
                for cat, res in self.categories.items()
            },
            "reproducibility": self.reproducibility,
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


def _sha256_file_optional(path: Optional[Union[str, Path]]) -> Optional[str]:
    if path is None:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _safe_git_info() -> Dict[str, Optional[str]]:
    branch: Optional[str] = None
    commit: Optional[str] = None
    try:
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        pass
    return {"git_branch": branch, "git_commit_sha": commit}


def _macro_mean(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    defined = [float(v) for v in values if v is not None]
    return {
        "mean": float(np.mean(defined)) if defined else None,
        "defined_categories": len(defined),
        "total_categories": len(values),
    }


def _compute_binary_image_stats(
    gt_labels: Sequence[int],
    scores: Sequence[float],
    threshold: float,
) -> Dict[str, Any]:
    preds = [1 if float(s) > float(threshold) else 0 for s in scores]
    tp = sum(1 for g, p in zip(gt_labels, preds) if g == 1 and p == 1)
    fp = sum(1 for g, p in zip(gt_labels, preds) if g == 0 and p == 1)
    fn = sum(1 for g, p in zip(gt_labels, preds) if g == 1 and p == 0)
    tn = sum(1 for g, p in zip(gt_labels, preds) if g == 0 and p == 0)

    precision = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    recall = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    f1 = (
        float(2 * tp / (2 * tp + fp + fn))
        if (2 * tp + fp + fn) > 0
        else None
    )
    normal_fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "normal_fpr": normal_fpr,
    }


class ComparativeEvaluator:
    """Reusable, leakage-safe comparative evaluator for PatchCore and U-Net."""

    def __init__(
        self,
        config: ComparativeEvaluationConfig,
        *,
        preprocessor: Optional[ImagePreprocessor] = None,
        mask_processor: Optional[MaskProcessor] = None,
    ) -> None:
        self.config = config
        self.preprocessor = preprocessor or ImagePreprocessor(
            ImagePreprocessConfig(target_size=config.target_size)
        )
        self.mask_processor = mask_processor or MaskProcessor(
            MaskPreprocessConfig(target_size=config.target_size)
        )

    def _validate_manifest_authorization(self, manifest_path: Path) -> Dict[str, Any]:
        norm_auth = self.config.authorized_split.strip().lower()
        if "test" in manifest_path.name.lower() and not (
            norm_auth == "test" and self.config.allow_test_split
        ):
            raise UnauthorizedSplitError(
                f"Access denied: test manifest '{manifest_path}' requires authorized_split='test' "
                f"and allow_test_split=True."
            )
        if not manifest_path.is_file():
            raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_split = str(data.get("split_name", "")).strip().lower()
        if manifest_split != norm_auth:
            raise UnauthorizedSplitError(
                f"Manifest split '{manifest_split}' mismatches authorized_split '{norm_auth}'."
            )
        if manifest_split == "test" and not self.config.allow_test_split:
            raise UnauthorizedSplitError("Refusing to evaluate test manifest without allow_test_split=True.")
        protocol = str(data.get("protocol", "")).strip()
        if protocol != self.config.expected_protocol:
            raise ValueError(
                f"Manifest protocol '{protocol}' mismatches expected_protocol '{self.config.expected_protocol}'."
            )
        return data

    @torch.no_grad()
    def evaluate_category(
        self,
        category: str,
        *,
        patchcore_model: PatchCoreModel,
        unet_segmentor: UNetSegmentor,
        records: Sequence[Union[ManifestRecord, Dict[str, Any]]],
        dataset_root: Union[str, Path],
        patchcore_threshold: Optional[CategoryThreshold] = None,
        patchcore_model_path: Optional[Union[str, Path]] = None,
        patchcore_memory_bank_path: Optional[Union[str, Path]] = None,
        patchcore_calibration_path: Optional[Union[str, Path]] = None,
    ) -> CategoryComparativeResult:
        """Evaluates PatchCore and U-Net independently on shared category records."""
        norm_cat = category.strip().lower()
        if norm_cat not in APPROVED_CATEGORIES:
            raise ValueError(f"Unapproved category '{category}'.")
        if patchcore_model.category != norm_cat:
            raise ValueError(f"PatchCore category '{patchcore_model.category}' != '{norm_cat}'.")
        if unet_segmentor.category != norm_cat:
            raise ValueError(f"UNetSegmentor category '{unet_segmentor.category}' != '{norm_cat}'.")
        if not records:
            raise ValueError(f"Empty evaluation records for category '{norm_cat}'.")

        root = Path(dataset_root)
        gt_labels: List[int] = []
        gt_masks_np: List[np.ndarray] = []
        pc_image_scores: List[float] = []
        pc_anom_maps: List[np.ndarray] = []
        unet_image_scores: List[float] = []
        unet_prob_maps_np: List[np.ndarray] = []
        unet_tracker = SegmentationMetricTracker(
            threshold=unet_segmentor.threshold, compute_ranking_metrics=True
        )

        pc_elapsed = 0.0
        unet_elapsed = 0.0

        for rec in records:
            r_cat = (rec.get("category") if isinstance(rec, dict) else rec.category).strip().lower()
            r_img = rec.get("image_path") if isinstance(rec, dict) else rec.image_path
            r_mask = rec.get("mask_path") if isinstance(rec, dict) else rec.mask_path
            r_anom = bool(rec.get("is_anomalous") if isinstance(rec, dict) else rec.is_anomalous)

            if r_cat != norm_cat:
                raise ValueError(
                    f"Cross-category sample '{r_img}' ('{r_cat}') in '{norm_cat}' evaluation."
                )

            prep_img = self.preprocessor.preprocess(root / r_img)
            img_tensor = prep_img.tensor.unsqueeze(0)
            prep_mask = self.mask_processor.process_mask(
                mask_input=(root / r_mask) if r_mask else None,
                expected_image_size=prep_img.original_size,
            )
            mask_tensor = prep_mask.tensor.unsqueeze(0)  # (1, 1, H, W)
            gt_labels.append(1 if r_anom else 0)
            gt_masks_np.append(prep_mask.tensor.squeeze(0).cpu().numpy())

            # 1. PatchCore inference
            t0 = time.perf_counter()
            pc_pred = patchcore_model.predict(img_tensor.to(patchcore_model.device))
            pc_elapsed += time.perf_counter() - t0
            pc_image_scores.append(pc_pred.image_score)
            pc_anom_maps.append(pc_pred.anomaly_map.squeeze().detach().cpu().numpy())

            # 2. U-Net inference
            t1 = time.perf_counter()
            u_pred = unet_segmentor.predict(img_tensor, category=norm_cat)
            unet_elapsed += time.perf_counter() - t1
            prob_2d = u_pred.probability_map
            unet_image_scores.append(float(torch.max(prob_2d).item()))
            unet_prob_maps_np.append(prob_2d.numpy())
            unet_tracker.update(prob_2d.unsqueeze(0).unsqueeze(0), mask_tensor, from_logits=False)

        num_samples = len(gt_labels)
        num_anomalous = sum(gt_labels)
        num_normal = num_samples - num_anomalous

        # PatchCore metrics
        pc_img_auroc = compute_image_auroc(gt_labels, pc_image_scores)
        pc_px_auroc = compute_pixel_auroc(gt_masks_np, pc_anom_maps)
        pc_px_ap = compute_pixel_ap(gt_masks_np, pc_anom_maps)
        pc_aupro = compute_aupro(
            gt_masks_np,
            pc_anom_maps,
            max_fpr=self.config.aupro_max_fpr,
            num_thresholds=self.config.aupro_num_thresholds,
        )

        pc_scores_arr = np.asarray(pc_image_scores, dtype=float)
        pc_ckpt_sha = _sha256_file_optional(patchcore_model_path)
        pc_bank_sha = _sha256_file_optional(patchcore_memory_bank_path)
        pc_calib_sha = _sha256_file_optional(patchcore_calibration_path)

        pc_thresh_val: Optional[float] = None
        pc_thresh_src: Optional[str] = None
        img_thresh_stats: Dict[str, Any] = {
            "tp": None,
            "fp": None,
            "fn": None,
            "tn": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "normal_fpr": None,
        }
        if patchcore_threshold is not None:
            if patchcore_threshold.category.strip().lower() != norm_cat:
                raise ValueError(
                    f"PatchCore threshold category '{patchcore_threshold.category}' != '{norm_cat}'."
                )
            if (
                pc_ckpt_sha is not None
                and patchcore_threshold.model_artifact_sha256 is not None
                and patchcore_threshold.model_artifact_sha256 != pc_ckpt_sha
            ):
                raise ValueError(
                    f"PatchCore threshold SHA-256 mismatch for '{norm_cat}': "
                    f"threshold references {patchcore_threshold.model_artifact_sha256}, model is {pc_ckpt_sha}."
                )
            pc_thresh_val = float(patchcore_threshold.threshold)
            pc_thresh_src = (
                f"calibrated:{patchcore_calibration_path}"
                if patchcore_calibration_path
                else "calibrated_category_threshold"
            )
            img_thresh_stats = _compute_binary_image_stats(gt_labels, pc_image_scores, pc_thresh_val)

        pc_bench = PatchCoreCategoryBenchmark(
            category=norm_cat,
            num_samples=num_samples,
            num_normal=num_normal,
            num_anomalous=num_anomalous,
            image_auroc=pc_img_auroc,
            pixel_auroc=pc_px_auroc,
            pixel_ap=pc_px_ap,
            aupro=pc_aupro,
            scoring_strategy=patchcore_model.scoring_strategy,
            image_threshold=pc_thresh_val,
            image_threshold_source=pc_thresh_src,
            image_precision=img_thresh_stats["precision"],
            image_recall=img_thresh_stats["recall"],
            image_f1=img_thresh_stats["f1"],
            image_normal_fpr=img_thresh_stats["normal_fpr"],
            image_tp=img_thresh_stats["tp"],
            image_fp=img_thresh_stats["fp"],
            image_fn=img_thresh_stats["fn"],
            image_tn=img_thresh_stats["tn"],
            image_scores_min=float(np.min(pc_scores_arr)),
            image_scores_max=float(np.max(pc_scores_arr)),
            image_scores_mean=float(np.mean(pc_scores_arr)),
            image_scores_std=float(np.std(pc_scores_arr)),
            eval_time_seconds=pc_elapsed,
            model_checkpoint_sha256=pc_ckpt_sha,
            memory_bank_sha256=pc_bank_sha,
            calibration_artifact_sha256=pc_calib_sha,
        )

        # U-Net metrics
        u_seg = unet_tracker.compute()
        u_img_auroc = compute_image_auroc(gt_labels, unet_image_scores)
        u_aupro = compute_aupro(
            gt_masks_np,
            unet_prob_maps_np,
            max_fpr=self.config.aupro_max_fpr,
            num_thresholds=self.config.aupro_num_thresholds,
        )
        u_calib = unet_segmentor.calibration
        u_bench = UNetCategoryBenchmark(
            category=norm_cat,
            num_samples=num_samples,
            num_normal=num_normal,
            num_anomalous=num_anomalous,
            pixel_auroc=u_seg.pixel_auroc,
            pixel_ap=u_seg.pixel_ap,
            aupro=u_aupro,
            image_auroc=u_img_auroc,
            image_score_rule="max(probability_map)",
            threshold=unet_segmentor.threshold,
            threshold_source=unet_segmentor.threshold_source,
            micro_dice=u_seg.micro_dice,
            micro_iou=u_seg.micro_iou,
            pixel_precision=u_seg.pixel_precision,
            pixel_recall=u_seg.pixel_recall,
            pixel_f1=u_seg.pixel_f1,
            defect_mean_dice=u_seg.defect_mean_dice,
            defect_mean_iou=u_seg.defect_mean_iou,
            normal_fp_area_pct=u_seg.normal_fp_area_pct,
            all_background_collapse=u_seg.all_background_collapse,
            all_one_saturation=u_seg.all_one_saturation,
            excessive_normal_fp=u_seg.excessive_normal_fp,
            non_finite_detected=u_seg.non_finite_detected,
            warnings=u_seg.warnings,
            eval_time_seconds=unet_elapsed,
            model_checkpoint_sha256=unet_segmentor.checkpoint_sha256,
            validation_metrics_sha256=u_calib.validation_metrics_sha256 if u_calib else None,
            threshold_sweep_sha256=u_calib.threshold_sweep_sha256 if u_calib else None,
        )

        comparable = {
            "pixel_auroc": {"patchcore": pc_bench.pixel_auroc, "unet": u_bench.pixel_auroc},
            "pixel_ap": {"patchcore": pc_bench.pixel_ap, "unet": u_bench.pixel_ap},
            "aupro_fpr_0_30": {"patchcore": pc_bench.aupro, "unet": u_bench.aupro},
            "image_auroc": {
                "patchcore": pc_bench.image_auroc,
                "unet_max_prob": u_bench.image_auroc,
                "note": "Threshold-free ranking only; PatchCore uses Euclidean k-NN distance max, U-Net uses max(sigmoid probability).",
            },
        }

        return CategoryComparativeResult(
            category=norm_cat,
            num_samples=num_samples,
            num_normal=num_normal,
            num_anomalous=num_anomalous,
            directly_comparable=comparable,
            patchcore=pc_bench,
            unet=u_bench,
        )

    def evaluate_manifest(
        self,
        *,
        manifest_path: Union[str, Path],
        dataset_root: Union[str, Path],
        patchcore_models: Dict[str, PatchCoreModel],
        unet_segmentors: Dict[str, UNetSegmentor],
        patchcore_calibration: Optional[CalibrationResult] = None,
        patchcore_model_paths: Optional[Dict[str, Union[str, Path]]] = None,
        patchcore_memory_bank_paths: Optional[Dict[str, Union[str, Path]]] = None,
        patchcore_calibration_path: Optional[Union[str, Path]] = None,
    ) -> ComparativeEvaluationReport:
        """Executes comparative evaluation on an explicitly authorized manifest."""
        m_path = Path(manifest_path)
        data = self._validate_manifest_authorization(m_path)
        records = data.get("records", [])
        if not records:
            raise ValueError(f"Manifest '{m_path}' contains zero records.")

        tracemalloc.start()
        t_start = time.perf_counter()

        by_cat: Dict[str, List[Dict[str, Any]]] = {c: [] for c in APPROVED_CATEGORIES}
        for r in records:
            c = str(r.get("category", "")).strip().lower()
            if c in by_cat:
                by_cat[c].append(r)

        cat_results: Dict[str, CategoryComparativeResult] = {}
        for cat in APPROVED_CATEGORIES:
            if not by_cat[cat]:
                continue
            if cat not in patchcore_models or cat not in unet_segmentors:
                raise KeyError(f"Missing PatchCore or U-Net model for category '{cat}'.")
            pc_thresh = (
                patchcore_calibration.category_thresholds.get(cat)
                if patchcore_calibration is not None
                else None
            )
            cat_results[cat] = self.evaluate_category(
                cat,
                patchcore_model=patchcore_models[cat],
                unet_segmentor=unet_segmentors[cat],
                records=by_cat[cat],
                dataset_root=dataset_root,
                patchcore_threshold=pc_thresh,
                patchcore_model_path=(patchcore_model_paths or {}).get(cat),
                patchcore_memory_bank_path=(patchcore_memory_bank_paths or {}).get(cat),
                patchcore_calibration_path=patchcore_calibration_path,
            )

        total_elapsed = time.perf_counter() - t_start
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        res_list = list(cat_results.values())
        macro_averages = {
            "patchcore": {
                "image_auroc": _macro_mean([r.patchcore.image_auroc for r in res_list]),
                "pixel_auroc": _macro_mean([r.patchcore.pixel_auroc for r in res_list]),
                "pixel_ap": _macro_mean([r.patchcore.pixel_ap for r in res_list]),
                "aupro": _macro_mean([r.patchcore.aupro for r in res_list]),
                "image_precision": _macro_mean([r.patchcore.image_precision for r in res_list]),
                "image_recall": _macro_mean([r.patchcore.image_recall for r in res_list]),
                "image_f1": _macro_mean([r.patchcore.image_f1 for r in res_list]),
                "image_normal_fpr": _macro_mean([r.patchcore.image_normal_fpr for r in res_list]),
            },
            "unet": {
                "pixel_auroc": _macro_mean([r.unet.pixel_auroc for r in res_list]),
                "pixel_ap": _macro_mean([r.unet.pixel_ap for r in res_list]),
                "aupro": _macro_mean([r.unet.aupro for r in res_list]),
                "image_auroc": _macro_mean([r.unet.image_auroc for r in res_list]),
                "micro_dice": _macro_mean([r.unet.micro_dice for r in res_list]),
                "micro_iou": _macro_mean([r.unet.micro_iou for r in res_list]),
                "pixel_precision": _macro_mean([r.unet.pixel_precision for r in res_list]),
                "pixel_recall": _macro_mean([r.unet.pixel_recall for r in res_list]),
                "defect_mean_dice": _macro_mean([r.unet.defect_mean_dice for r in res_list]),
                "defect_mean_iou": _macro_mean([r.unet.defect_mean_iou for r in res_list]),
                "normal_fp_area_pct": _macro_mean([r.unet.normal_fp_area_pct for r in res_list]),
            },
        }

        reproducibility = {
            "evaluation_code_version": EVALUATION_CODE_VERSION,
            **_safe_git_info(),
            "protocol": self.config.expected_protocol,
            "split_name": self.config.authorized_split,
            "manifest_path": m_path.as_posix(),
            "manifest_sha256": _sha256_file_optional(m_path),
            "seed": self.config.seed,
            "preprocessing": {
                "image": asdict(self.preprocessor.config),
                "mask": asdict(self.mask_processor.config),
            },
            "metric_configuration": {
                "aupro_max_fpr": self.config.aupro_max_fpr,
                "aupro_num_thresholds": self.config.aupro_num_thresholds,
                "unet_thresholds": {c: r.unet.threshold for c, r in cat_results.items()},
                "patchcore_thresholds": {c: r.patchcore.image_threshold for c, r in cat_results.items()},
            },
            "environment": {
                "python": platform.python_version(),
                "torch": torch.__version__,
                "torchvision": torchvision.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "sklearn": sklearn.__version__,
                "devices": {
                    c: {
                        "patchcore": str(patchcore_models[c].device),
                        "unet": str(unet_segmentors[c].model.device),
                    }
                    for c in cat_results
                },
            },
            "runtime": {
                "total_eval_time_seconds": total_elapsed,
                "peak_traced_memory_mb": round(peak_bytes / (1024.0 * 1024.0), 3),
            },
        }

        return ComparativeEvaluationReport(
            evaluation_name=f"comparative_{self.config.expected_protocol}_{self.config.authorized_split}",
            protocol=self.config.expected_protocol,
            split_name=self.config.authorized_split,
            evaluated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            total_samples=sum(r.num_samples for r in res_list),
            total_normal=sum(r.num_normal for r in res_list),
            total_anomalous=sum(r.num_anomalous for r in res_list),
            macro_averages=macro_averages,
            categories=cat_results,
            reproducibility=reproducibility,
        )
