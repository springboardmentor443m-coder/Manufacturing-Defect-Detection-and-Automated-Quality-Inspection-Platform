"""VisionInspect AI - PatchCore Evaluation Pipeline and Metric Suite.

Provides a robust, leakage-safe evaluation pipeline for category-isolated
PatchCore models:
- Computes Image AUROC, Pixel AUROC, Pixel Average Precision (AP), and AUPRO (up to 0.30 FPR).
- Strictly handles edge cases such as single-class splits without crashing or fabricating values.
- Enforces category boundary isolation during evaluation.
- Generates structured, reproducible JSON evaluation reports.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from scipy.integrate import trapezoid
from scipy.ndimage import label as nd_label
from sklearn.metrics import average_precision_score, roc_auc_score

from src.dataset.manifest import ManifestRecord
from src.preprocessing.mask_processor import MaskProcessor
from src.preprocessing.preprocessor import ImagePreprocessor
from .feature_extractor import PatchCoreError
from .model import APPROVED_CATEGORIES, ModelNotFittedError, PatchCoreModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Custom Exceptions
# ---------------------------------------------------------------------------

class EvaluationError(PatchCoreError):
    """Base exception for evaluation pipeline errors."""


class InvalidEvaluationDataError(EvaluationError):
    """Raised when evaluation data fails schema, category, or integrity checks."""


class MetricComputationError(EvaluationError):
    """Raised when metric computation encounters an unrecoverable mathematical error."""


# ---------------------------------------------------------------------------
# Metric Implementations
# ---------------------------------------------------------------------------

def compute_image_auroc(
    labels: Sequence[int],
    scores: Sequence[float],
) -> Optional[float]:
    """Computes Image-level Area Under the ROC Curve (AUROC).

    Args:
        labels: Sequence of ground-truth binary labels (0=normal, 1=anomalous).
        scores: Sequence of continuous image anomaly scores.

    Returns:
        AUROC as float in [0.0, 1.0], or None if only a single class is present.

    Raises:
        InvalidEvaluationDataError: If input lengths mismatch or are empty.
    """
    if len(labels) == 0 or len(scores) == 0:
        raise InvalidEvaluationDataError("Cannot compute Image AUROC on empty labels or scores.")
    if len(labels) != len(scores):
        raise InvalidEvaluationDataError(
            f"Length mismatch: {len(labels)} labels vs {len(scores)} scores."
        )

    labels_arr = np.asarray(labels, dtype=int)
    scores_arr = np.asarray(scores, dtype=float)

    if np.isnan(scores_arr).any() or np.isinf(scores_arr).any():
        raise MetricComputationError("Anomaly scores contain NaN or Inf values.")

    unique_labels = np.unique(labels_arr)
    if len(unique_labels) < 2:
        logger.info(
            "Image AUROC is undefined for single-class data (present classes: %s). Returning None.",
            unique_labels.tolist(),
        )
        return None

    try:
        score = float(roc_auc_score(labels_arr, scores_arr))
        return score
    except Exception as e:
        logger.warning("Failed to compute Image AUROC: %s", e)
        return None


def compute_pixel_auroc(
    masks: Sequence[Union[torch.Tensor, np.ndarray]],
    anomaly_maps: Sequence[Union[torch.Tensor, np.ndarray]],
) -> Optional[float]:
    """Computes Pixel-level Area Under the ROC Curve (AUROC).

    Args:
        masks: Sequence of 2D or 3D binary ground-truth masks (0=normal, 1=defect).
        anomaly_maps: Sequence of 2D or 3D continuous pixel anomaly heatmaps.

    Returns:
        Pixel AUROC as float in [0.0, 1.0], or None if only a single pixel class is present.

    Raises:
        InvalidEvaluationDataError: If lengths mismatch or inputs are empty.
    """
    if len(masks) == 0 or len(anomaly_maps) == 0:
        raise InvalidEvaluationDataError("Cannot compute Pixel AUROC on empty masks or maps.")
    if len(masks) != len(anomaly_maps):
        raise InvalidEvaluationDataError(
            f"Length mismatch: {len(masks)} masks vs {len(anomaly_maps)} maps."
        )

    flat_gts: List[np.ndarray] = []
    flat_preds: List[np.ndarray] = []

    for idx, (m, a) in enumerate(zip(masks, anomaly_maps)):
        m_np = m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else np.asarray(m)
        a_np = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)

        m_flat = (m_np.squeeze() > 0.5).astype(np.int32).flatten()
        a_flat = a_np.squeeze().astype(np.float64).flatten()

        if m_flat.shape[0] != a_flat.shape[0]:
            raise InvalidEvaluationDataError(
                f"Pixel count mismatch at sample {idx}: mask has {m_flat.shape[0]} "
                f"pixels, anomaly map has {a_flat.shape[0]} pixels."
            )

        flat_gts.append(m_flat)
        flat_preds.append(a_flat)

    all_gts = np.concatenate(flat_gts, axis=0)
    all_preds = np.concatenate(flat_preds, axis=0)

    if np.isnan(all_preds).any() or np.isinf(all_preds).any():
        raise MetricComputationError("Pixel anomaly maps contain NaN or Inf values.")

    unique_gts = np.unique(all_gts)
    if len(unique_gts) < 2:
        logger.info(
            "Pixel AUROC is undefined for single-class pixel data (classes: %s). Returning None.",
            unique_gts.tolist(),
        )
        return None

    try:
        return float(roc_auc_score(all_gts, all_preds))
    except Exception as e:
        logger.warning("Failed to compute Pixel AUROC: %s", e)
        return None


def compute_pixel_ap(
    masks: Sequence[Union[torch.Tensor, np.ndarray]],
    anomaly_maps: Sequence[Union[torch.Tensor, np.ndarray]],
) -> Optional[float]:
    """Computes Pixel-level Average Precision (AP / PR-AUC).

    Args:
        masks: Sequence of binary ground-truth masks.
        anomaly_maps: Sequence of continuous pixel anomaly heatmaps.

    Returns:
        Pixel Average Precision as float in [0.0, 1.0], or None if single-class.
    """
    if len(masks) == 0 or len(anomaly_maps) == 0:
        raise InvalidEvaluationDataError("Cannot compute Pixel AP on empty masks or maps.")
    if len(masks) != len(anomaly_maps):
        raise InvalidEvaluationDataError(
            f"Length mismatch: {len(masks)} masks vs {len(anomaly_maps)} maps."
        )

    flat_gts: List[np.ndarray] = []
    flat_preds: List[np.ndarray] = []

    for idx, (m, a) in enumerate(zip(masks, anomaly_maps)):
        m_np = m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else np.asarray(m)
        a_np = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)

        m_flat = (m_np.squeeze() > 0.5).astype(np.int32).flatten()
        a_flat = a_np.squeeze().astype(np.float64).flatten()

        flat_gts.append(m_flat)
        flat_preds.append(a_flat)

    all_gts = np.concatenate(flat_gts, axis=0)
    all_preds = np.concatenate(flat_preds, axis=0)

    if np.isnan(all_preds).any() or np.isinf(all_preds).any():
        raise MetricComputationError("Pixel anomaly maps contain NaN or Inf values.")

    unique_gts = np.unique(all_gts)
    if len(unique_gts) < 2:
        logger.info(
            "Pixel AP is undefined for single-class pixel data (classes: %s). Returning None.",
            unique_gts.tolist(),
        )
        return None

    try:
        return float(average_precision_score(all_gts, all_preds))
    except Exception as e:
        logger.warning("Failed to compute Pixel AP: %s", e)
        return None


def compute_aupro(
    masks: Sequence[Union[torch.Tensor, np.ndarray]],
    anomaly_maps: Sequence[Union[torch.Tensor, np.ndarray]],
    max_fpr: float = 0.30,
    num_thresholds: int = 1000,
) -> Optional[float]:
    """Computes Area Under the Per-Region Overlap curve (AUPRO) normalized to [0, 1].

    Per standard MVTec AD evaluation benchmark:
    1. Defect regions are 8-connected components in binary ground-truth defect masks.
    2. Overlap is computed per region across thresholds.
    3. PRO is the mean overlap across all connected component regions.
    4. FPR is computed over all nominal (background) pixels across all images.
    5. The PRO curve is integrated with respect to FPR up to max_fpr (default: 0.30)
       and normalized by dividing by max_fpr.

    Args:
        masks: Sequence of binary ground-truth masks.
        anomaly_maps: Sequence of continuous pixel anomaly heatmaps.
        max_fpr: Maximum false positive rate limit for integration (default: 0.30).
        num_thresholds: Number of evaluation thresholds for curve estimation (default: 1000).

    Returns:
        Normalized AUPRO as float in [0.0, 1.0], or None if no defect regions exist.
    """
    if len(masks) == 0 or len(anomaly_maps) == 0:
        raise InvalidEvaluationDataError("Cannot compute AUPRO on empty masks or maps.")
    if len(masks) != len(anomaly_maps):
        raise InvalidEvaluationDataError(
            f"Length mismatch: {len(masks)} masks vs {len(anomaly_maps)} maps."
        )
    if max_fpr <= 0.0 or max_fpr > 1.0:
        raise ValueError(f"max_fpr must be in (0.0, 1.0], got {max_fpr}")

    structure = np.ones((3, 3), dtype=int)  # 8-connectivity

    region_scores_list: List[np.ndarray] = []
    normal_scores_list: List[np.ndarray] = []

    for idx, (m, a) in enumerate(zip(masks, anomaly_maps)):
        m_np = m.detach().cpu().numpy() if isinstance(m, torch.Tensor) else np.asarray(m)
        a_np = a.detach().cpu().numpy() if isinstance(a, torch.Tensor) else np.asarray(a)

        m_sq = (m_np.squeeze() > 0.5).astype(bool)
        a_sq = a_np.squeeze().astype(np.float64)

        if m_sq.shape != a_sq.shape:
            raise InvalidEvaluationDataError(
                f"Shape mismatch at sample {idx}: mask {m_sq.shape} vs map {a_sq.shape}"
            )

        # Collect normal (background) pixel scores
        normal_scores = a_sq[~m_sq]
        if normal_scores.size > 0:
            normal_scores_list.append(normal_scores)

        # Extract connected defect regions if any foreground pixels exist
        if np.any(m_sq):
            labeled_mask, num_features = nd_label(m_sq, structure=structure)
            for feat_id in range(1, num_features + 1):
                reg_mask = (labeled_mask == feat_id)
                reg_scores = a_sq[reg_mask]
                if reg_scores.size > 0:
                    region_scores_list.append(np.sort(reg_scores))

    # If no defect regions are present (e.g. 100% normal validation split), AUPRO is undefined
    if len(region_scores_list) == 0:
        logger.info("No defect regions found across dataset; AUPRO is undefined. Returning None.")
        return None

    if len(normal_scores_list) == 0:
        logger.info("No normal pixels found across dataset; AUPRO is undefined. Returning None.")
        return None

    all_normal_scores = np.sort(np.concatenate(normal_scores_list, axis=0))
    total_normal_pixels = all_normal_scores.shape[0]

    if total_normal_pixels == 0:
        return None

    # Determine threshold range: from global max score down to score corresponding to max_fpr
    global_max = float(all_normal_scores[-1])
    for reg_s in region_scores_list:
        if reg_s.size > 0 and reg_s[-1] > global_max:
            global_max = float(reg_s[-1])

    # Find lower bound threshold where FPR exceeds max_fpr
    cutoff_idx = int(np.floor((1.0 - max_fpr) * total_normal_pixels))
    cutoff_idx = max(0, min(cutoff_idx, total_normal_pixels - 1))
    min_thresh = float(all_normal_scores[cutoff_idx]) - 1e-6

    thresholds = np.linspace(global_max + 1e-6, min_thresh, num=num_thresholds)

    fprs: List[float] = []
    pros: List[float] = []

    for t in thresholds:
        # Vectorized FPR via searchsorted
        fp_count = total_normal_pixels - np.searchsorted(all_normal_scores, t, side="left")
        fpr = fp_count / total_normal_pixels

        # Compute per-region overlap at threshold t
        overlaps = []
        for reg_s in region_scores_list:
            overlap = (reg_s.shape[0] - np.searchsorted(reg_s, t, side="left")) / reg_s.shape[0]
            overlaps.append(overlap)

        pro = float(np.mean(overlaps))
        fprs.append(float(fpr))
        pros.append(pro)

        if fpr > max_fpr:
            break

    if not fprs:
        return 0.0

    fprs_arr = np.asarray(fprs, dtype=np.float64)
    pros_arr = np.asarray(pros, dtype=np.float64)

    # Aggregate by unique FPRs taking the upper envelope (max PRO achieved per FPR)
    unique_fprs, inverse_indices = np.unique(fprs_arr, return_inverse=True)
    max_pros = np.array([
        float(np.max(pros_arr[inverse_indices == i])) for i in range(len(unique_fprs))
    ])

    # Ensure curve starts at FPR=0.0
    if unique_fprs[0] > 0.0:
        unique_fprs = np.insert(unique_fprs, 0, 0.0)
        max_pros = np.insert(max_pros, 0, 0.0)

    # Boundary handling for integration up to max_fpr
    if unique_fprs[-1] < max_fpr:
        unique_fprs = np.append(unique_fprs, max_fpr)
        max_pros = np.append(max_pros, max_pros[-1])
    elif unique_fprs[-1] > max_fpr:
        last_pro = float(np.interp(max_fpr, unique_fprs, max_pros))
        valid_mask = unique_fprs <= max_fpr
        unique_fprs = np.append(unique_fprs[valid_mask], max_fpr)
        max_pros = np.append(max_pros[valid_mask], last_pro)

    # Trapezoidal integration up to max_fpr
    raw_aupro = float(trapezoid(max_pros, unique_fprs))
    norm_aupro = raw_aupro / max_fpr

    # Safeguard against numerical precision drift
    norm_aupro = max(0.0, min(1.0, norm_aupro))
    return float(norm_aupro)


# ---------------------------------------------------------------------------
# Structured Report Containers
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CategoryEvaluationResult:
    """Structured evaluation metrics and provenance for a single product category."""

    category: str
    num_samples: int
    num_normal: int
    num_anomalous: int
    image_auroc: Optional[float]
    pixel_auroc: Optional[float]
    pixel_ap: Optional[float]
    aupro: Optional[float]
    eval_time_seconds: float
    model_artifact_path: Optional[str]
    model_artifact_sha256: Optional[str]
    image_scores_min: float
    image_scores_max: float
    image_scores_mean: float
    image_scores_std: float
    configuration: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AggregateEvaluationReport:
    """Consolidated evaluation report encompassing all evaluated categories."""

    evaluation_name: str
    split_name: str
    protocol: str
    evaluated_at_utc: str
    total_samples: int
    total_normal: int
    total_anomalous: int
    mean_image_auroc: Optional[float]
    mean_pixel_auroc: Optional[float]
    mean_pixel_ap: Optional[float]
    mean_aupro: Optional[float]
    total_eval_time_seconds: float
    categories: Dict[str, CategoryEvaluationResult] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts report to dictionary representation."""
        cat_dicts = {}
        for cat_name, res in self.categories.items():
            cat_dicts[cat_name] = asdict(res)

        latency_ms = (
            round(self.total_eval_time_seconds / self.total_samples * 1000.0, 2)
            if self.total_samples > 0
            else None
        )
        throughput = (
            round(self.total_samples / self.total_eval_time_seconds, 2)
            if self.total_eval_time_seconds > 0
            else None
        )

        return {
            "evaluation_name": self.evaluation_name,
            "split_name": self.split_name,
            "protocol": self.protocol,
            "evaluated_at_utc": self.evaluated_at_utc,
            "total_samples": self.total_samples,
            "total_normal": self.total_normal,
            "total_anomalous": self.total_anomalous,
            "mean_image_auroc": self.mean_image_auroc,
            "mean_pixel_auroc": self.mean_pixel_auroc,
            "mean_pixel_ap": self.mean_pixel_ap,
            "mean_aupro": self.mean_aupro,
            "total_eval_time_seconds": self.total_eval_time_seconds,
            "latency_ms_per_image": latency_ms,
            "throughput_fps": throughput,
            "categories": cat_dicts,
        }

    def save_json(self, path: Union[str, Path]) -> Path:
        """Serializes aggregate report to JSON atomically."""
        target_path = Path(path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = target_path.with_suffix(target_path.suffix + ".tmp")
        try:
            with open(temp_path, "w", encoding="utf-8") as f:
                json.dump(self.to_dict(), f, indent=2)
            temp_path.replace(target_path)
        except Exception:
            if temp_path.exists():
                temp_path.unlink()
            raise

        logger.info("Saved evaluation report to %s", target_path)
        return target_path


# ---------------------------------------------------------------------------
# High-Level Evaluation Orchestrator
# ---------------------------------------------------------------------------

class PatchCoreEvaluator:
    """Leakage-safe, modular evaluation pipeline for PatchCore models.

    Orchestrates:
    - Preprocessing of query images via ImagePreprocessor.
    - Preprocessing of binary defect masks via MaskProcessor (nearest-neighbor resizing).
    - Batch-safe or sample-wise inference via PatchCoreModel.
    - Ground-truth alignment and cryptographic provenance tracking.
    - Comprehensive metric computation (Image AUROC, Pixel AUROC, Pixel AP, AUPRO).
    - Single-class edge-case handling and structured JSON report generation.
    """

    def __init__(
        self,
        preprocessor: Optional[ImagePreprocessor] = None,
        mask_processor: Optional[MaskProcessor] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Initializes the PatchCoreEvaluator.

        Args:
            preprocessor: Optional ImagePreprocessor instance.
            mask_processor: Optional MaskProcessor instance.
            device: Optional torch device.
        """
        self.preprocessor = preprocessor or ImagePreprocessor()
        self.mask_processor = mask_processor or MaskProcessor()
        self.device = torch.device(device) if device is not None else torch.device("cpu")

    @staticmethod
    def _calculate_file_sha256(path: Union[str, Path]) -> str:
        """Calculates SHA-256 hash of a file."""
        p = Path(path)
        if not p.is_file():
            return ""
        hasher = hashlib.sha256()
        with open(p, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        return hasher.hexdigest()

    def evaluate_category(
        self,
        model: PatchCoreModel,
        records: List[Union[ManifestRecord, Dict[str, Any]]],
        dataset_root: Union[str, Path],
        compute_pixel_metrics: bool = True,
        model_artifact_path: Optional[Union[str, Path]] = None,
    ) -> CategoryEvaluationResult:
        """Evaluates a fitted PatchCoreModel on records corresponding to its category.

        Args:
            model: Fitted PatchCoreModel configured for the target category.
            records: List of ManifestRecord instances or dicts for the category.
            dataset_root: Root directory of raw MVTec AD images.
            compute_pixel_metrics: Whether to evaluate pixel-level AUROC, AP, and AUPRO.
            model_artifact_path: Optional path to the serialized model artifact for checksumming.

        Returns:
            CategoryEvaluationResult dataclass.

        Raises:
            ModelNotFittedError: If model is unfitted.
            InvalidEvaluationDataError: If records contain wrong category or empty data.
        """
        if not model.is_fitted:
            raise ModelNotFittedError(
                f"Cannot evaluate unfitted PatchCoreModel for category '{model.category}'."
            )

        if not records:
            raise InvalidEvaluationDataError(
                f"No records provided for category '{model.category}' evaluation."
            )

        cat = model.category
        root = Path(dataset_root)
        start_time = time.perf_counter()

        image_scores: List[float] = []
        gt_labels: List[int] = []
        anomaly_maps: List[np.ndarray] = []
        masks: List[np.ndarray] = []

        for rec in records:
            # Parse record
            if isinstance(rec, dict):
                r_cat = rec.get("category", "")
                r_img_path = rec.get("image_path", "")
                r_mask_path = rec.get("mask_path")
                r_is_anomalous = bool(rec.get("is_anomalous", False))
            else:
                r_cat = rec.category
                r_img_path = rec.image_path
                r_mask_path = rec.mask_path
                r_is_anomalous = bool(rec.is_anomalous)

            # Strict category boundary enforcement
            if r_cat != cat:
                raise InvalidEvaluationDataError(
                    f"Category mismatch in evaluation record! Model expects '{cat}', got '{r_cat}' ({r_img_path})."
                )

            # 1. Preprocess RGB image
            img_abs = root / r_img_path
            prep_img = self.preprocessor.preprocess(img_abs)
            img_tensor = prep_img.tensor.unsqueeze(0).to(model.device)  # (1, 3, H, W)

            # 2. Run inference
            pred = model.predict(img_tensor)
            img_score = pred.image_score
            image_scores.append(img_score)
            gt_labels.append(1 if r_is_anomalous else 0)

            # 3. Collect pixel-level maps and ground-truth masks if requested
            if compute_pixel_metrics:
                # Continuous anomaly map (1, 1, H, W) -> (H, W)
                anom_map_np = pred.anomaly_map.squeeze().detach().cpu().numpy()
                anomaly_maps.append(anom_map_np)

                # Resolve and preprocess ground-truth mask
                mask_abs = (root / r_mask_path) if r_mask_path else None
                prep_mask = self.mask_processor.process_mask(
                    mask_input=mask_abs,
                    expected_image_size=prep_img.original_size,
                )
                mask_np = prep_mask.tensor.squeeze().cpu().numpy()
                masks.append(mask_np)

        eval_duration = time.perf_counter() - start_time
        num_samples = len(gt_labels)
        num_anomalous = sum(gt_labels)
        num_normal = num_samples - num_anomalous

        # Score distributions
        scores_arr = np.asarray(image_scores, dtype=float)
        gt_arr = np.asarray(gt_labels, dtype=int)
        sc_min = float(np.min(scores_arr))
        sc_max = float(np.max(scores_arr))
        sc_mean = float(np.mean(scores_arr))
        sc_std = float(np.std(scores_arr))

        norm_scores = scores_arr[gt_arr == 0]
        norm_stats = (
            {
                "min": float(np.min(norm_scores)),
                "max": float(np.max(norm_scores)),
                "mean": float(np.mean(norm_scores)),
                "std": float(np.std(norm_scores)),
            }
            if norm_scores.size > 0
            else None
        )

        anom_scores = scores_arr[gt_arr == 1]
        anom_stats = (
            {
                "min": float(np.min(anom_scores)),
                "max": float(np.max(anom_scores)),
                "mean": float(np.mean(anom_scores)),
                "std": float(np.std(anom_scores)),
            }
            if anom_scores.size > 0
            else None
        )

        # Compute metrics
        img_auroc = compute_image_auroc(gt_labels, image_scores)

        px_auroc: Optional[float] = None
        px_ap: Optional[float] = None
        aupro: Optional[float] = None

        if compute_pixel_metrics and len(masks) > 0:
            px_auroc = compute_pixel_auroc(masks, anomaly_maps)
            px_ap = compute_pixel_ap(masks, anomaly_maps)
            aupro = compute_aupro(masks, anomaly_maps, max_fpr=0.30)

        # Artifact checksum
        art_sha256 = (
            self._calculate_file_sha256(model_artifact_path)
            if model_artifact_path
            else None
        )

        return CategoryEvaluationResult(
            category=cat,
            num_samples=num_samples,
            num_normal=num_normal,
            num_anomalous=num_anomalous,
            image_auroc=img_auroc,
            pixel_auroc=px_auroc,
            pixel_ap=px_ap,
            aupro=aupro,
            eval_time_seconds=eval_duration,
            model_artifact_path=str(model_artifact_path) if model_artifact_path else None,
            model_artifact_sha256=art_sha256,
            image_scores_min=sc_min,
            image_scores_max=sc_max,
            image_scores_mean=sc_mean,
            image_scores_std=sc_std,
            configuration={
                "scoring_strategy": model.scoring_strategy,
                "sampling_ratio": model.sampling_ratio,
                "feature_dim": model.feature_dim,
                "spatial_resolution": list(model.spatial_resolution),
                "target_size": list(model.target_size),
                "device": str(model.device),
                "normal_scores": norm_stats,
                "anomalous_scores": anom_stats,
                "latency_ms_per_image": round(eval_duration / num_samples * 1000.0, 2),
                "throughput_fps": round(num_samples / eval_duration, 2),
            },
        )

    def evaluate_manifest(
        self,
        models: Dict[str, PatchCoreModel],
        manifest_path: Union[str, Path],
        dataset_root: Union[str, Path],
        split_name: str = "val",
        protocol: str = "Protocol A",
        compute_pixel_metrics: bool = True,
        model_artifact_paths: Optional[Dict[str, Union[str, Path]]] = None,
    ) -> AggregateEvaluationReport:
        """Evaluates multiple category models against a dataset split manifest.

        Args:
            models: Mapping of category name to fitted PatchCoreModel instance.
            manifest_path: Path to split manifest JSON file.
            dataset_root: Root directory of raw MVTec AD images.
            split_name: Name of evaluated split (e.g. 'val', 'test').
            protocol: Name of protocol (e.g. 'Protocol A').
            compute_pixel_metrics: Whether to evaluate pixel-level metrics.
            model_artifact_paths: Optional dict mapping category to artifact path on disk.

        Returns:
            AggregateEvaluationReport dataclass.
        """
        p_manifest = Path(manifest_path)
        if not p_manifest.is_file():
            raise FileNotFoundError(f"Manifest not found: {p_manifest}")

        with open(p_manifest, "r", encoding="utf-8") as f:
            data = json.load(f)

        records = data.get("records", [])
        if not records:
            raise InvalidEvaluationDataError(f"No records found in manifest: {p_manifest}")

        # Group records by category
        records_by_cat: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            cat = r.get("category", "")
            if cat in APPROVED_CATEGORIES:
                records_by_cat.setdefault(cat, []).append(r)

        cat_results: Dict[str, CategoryEvaluationResult] = {}
        total_time = 0.0

        for cat, cat_records in sorted(records_by_cat.items()):
            if cat not in models:
                logger.warning(
                    "No model provided for category '%s'; skipping evaluation.", cat
                )
                continue

            model = models[cat]
            art_path = (
                model_artifact_paths.get(cat) if model_artifact_paths else None
            )

            res = self.evaluate_category(
                model=model,
                records=cat_records,
                dataset_root=dataset_root,
                compute_pixel_metrics=compute_pixel_metrics,
                model_artifact_path=art_path,
            )
            cat_results[cat] = res
            total_time += res.eval_time_seconds

        total_samples = sum(r.num_samples for r in cat_results.values())
        total_normal = sum(r.num_normal for r in cat_results.values())
        total_anomalous = sum(r.num_anomalous for r in cat_results.values())

        # Compute mean metrics across categories where metric is defined (not None)
        img_aurocs = [r.image_auroc for r in cat_results.values() if r.image_auroc is not None]
        mean_img_auroc = float(np.mean(img_aurocs)) if img_aurocs else None

        px_aurocs = [r.pixel_auroc for r in cat_results.values() if r.pixel_auroc is not None]
        mean_px_auroc = float(np.mean(px_aurocs)) if px_aurocs else None

        px_aps = [r.pixel_ap for r in cat_results.values() if r.pixel_ap is not None]
        mean_px_ap = float(np.mean(px_aps)) if px_aps else None

        aupros = [r.aupro for r in cat_results.values() if r.aupro is not None]
        mean_aupro = float(np.mean(aupros)) if aupros else None

        return AggregateEvaluationReport(
            evaluation_name=f"PatchCore_{split_name}_evaluation",
            split_name=split_name,
            protocol=protocol,
            evaluated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            total_samples=total_samples,
            total_normal=total_normal,
            total_anomalous=total_anomalous,
            mean_image_auroc=mean_img_auroc,
            mean_pixel_auroc=mean_px_auroc,
            mean_pixel_ap=mean_px_ap,
            mean_aupro=mean_aupro,
            total_eval_time_seconds=total_time,
            categories=cat_results,
        )
