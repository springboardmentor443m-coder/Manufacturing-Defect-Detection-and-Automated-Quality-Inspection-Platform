"""VisionInspect AI - Protocol-B-Isolated PatchCore Training & Calibration Utilities.

Builds and calibrates category-isolated PatchCore models strictly from Protocol B
normal-only training and validation records without touching Protocol A artifacts
or accessing held-out Protocol B test data.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import logging
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.dataset.manifest import ManifestRecord
from src.preprocessing.preprocessor import ImagePreprocessConfig, ImagePreprocessor

from .calibration import (
    CalibrationConfig,
    CalibrationResult,
    CategoryThreshold,
    InvalidCalibrationDataError,
    PatchCoreThresholdCalibrator,
)
from .memory_bank import CategoryMismatchError, PatchMemoryBank
from .model import APPROVED_CATEGORIES, InvalidTrainingDataError, PatchCoreModel

logger = logging.getLogger(__name__)

EXPECTED_PROTOCOL_B_NAME: str = "protocol_b_supervised_unet"
DEFAULT_PROTOCOL_B_MODELS_DIR: Path = Path("artifacts/models/patchcore_protocol_b")
DEFAULT_PROTOCOL_B_REPORTS_DIR: Path = Path("artifacts/reports/patchcore_protocol_b")


def compute_file_sha256(path: Union[str, Path]) -> str:
    """Computes lowercase SHA-256 hex digest of an existing file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for SHA-256 calculation: {p}")
    hasher = hashlib.sha256()
    with open(p, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def set_patchcore_deterministic_seed(seed: int) -> None:
    """Sets deterministic random seeds across Python, NumPy, and PyTorch."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


@dataclass(frozen=True)
class ProtocolBNormalSplitLoad:
    """Normal-only category-isolated records extracted from a permitted Protocol B split."""

    category: str
    split_name: str
    protocol: str
    manifest_path: str
    manifest_sha256: str
    total_manifest_records: int
    total_category_records: int
    records: Tuple[ManifestRecord, ...]


def load_protocol_b_normal_records(
    manifest_path: Union[str, Path],
    expected_category: str,
    *,
    expected_split: str,
) -> ProtocolBNormalSplitLoad:
    """Loads normal-only (`is_anomalous == False`) category records from Protocol B train/val.

    Refuses any test manifest or non-train/val split to enforce strict test-data isolation.
    """
    norm_cat = expected_category.strip().lower()
    if norm_cat not in APPROVED_CATEGORIES:
        raise ValueError(f"Unapproved category '{expected_category}'. Expected {APPROVED_CATEGORIES}")

    norm_expected_split = expected_split.strip().lower()
    if norm_expected_split not in ("train", "val"):
        raise ValueError(
            f"Protocol B PatchCore fitting/calibration only permits 'train' or 'val' splits, "
            f"got '{expected_split}'."
        )

    p = Path(manifest_path)
    if "test" in p.name.lower():
        raise InvalidTrainingDataError(
            f"Protocol violation: prohibited test manifest path '{p}'."
        )
    if not p.is_file():
        raise FileNotFoundError(f"Protocol B manifest not found: {p}")

    data = json.loads(p.read_text(encoding="utf-8"))
    protocol = data.get("protocol")
    if protocol != EXPECTED_PROTOCOL_B_NAME:
        raise InvalidTrainingDataError(
            f"Manifest '{p}' protocol must be '{EXPECTED_PROTOCOL_B_NAME}', got {protocol!r}."
        )

    split_name = str(data.get("split_name", "")).strip().lower()
    if split_name != norm_expected_split:
        raise InvalidTrainingDataError(
            f"Manifest '{p}' split_name mismatch: expected '{norm_expected_split}', got {split_name!r}."
        )

    raw_records = data.get("records", [])
    cat_records: List[ManifestRecord] = []
    normal_records: List[ManifestRecord] = []

    for r in raw_records:
        if str(r.get("category", "")).strip().lower() != norm_cat:
            continue
        rec = ManifestRecord(
            image_path=str(r["image_path"]),
            mask_path=r.get("mask_path"),
            category=norm_cat,
            split=str(r["split"]).strip().lower(),
            defect_type=str(r["defect_type"]),
            is_anomalous=bool(r["is_anomalous"]),
            image_width=int(r["image_width"]),
            image_height=int(r["image_height"]),
            image_format=str(r["image_format"]),
            file_size_bytes=int(r["file_size_bytes"]),
            image_sha256=str(r["image_sha256"]),
            validation_status=str(r["validation_status"]),
        )
        cat_records.append(rec)
        if not rec.is_anomalous:
            normal_records.append(rec)

    if not normal_records:
        raise InvalidTrainingDataError(
            f"Manifest '{p}' contains 0 normal records for category '{norm_cat}'."
        )

    return ProtocolBNormalSplitLoad(
        category=norm_cat,
        split_name=norm_expected_split,
        protocol=protocol,
        manifest_path=str(p),
        manifest_sha256=compute_file_sha256(p),
        total_manifest_records=len(raw_records),
        total_category_records=len(cat_records),
        records=tuple(normal_records),
    )


def verify_normal_records_isolated(
    records: Sequence[ManifestRecord],
    *,
    expected_category: str,
    expected_split: str,
    purpose: str,
) -> None:
    """Validates category isolation, split identity, and zero defective samples."""
    norm_cat = expected_category.strip().lower()
    norm_split = expected_split.strip().lower()
    err_cls = InvalidCalibrationDataError if purpose == "calibration" else InvalidTrainingDataError

    if not records:
        raise err_cls(f"Empty normal-only record sequence provided for {purpose} ({norm_cat}).")

    seen_paths: set[str] = set()
    seen_shas: set[str] = set()
    for rec in records:
        if rec.category.strip().lower() != norm_cat:
            raise CategoryMismatchError(
                f"Category mismatch in {purpose}: expected '{norm_cat}', got '{rec.category}'."
            )
        if rec.split.strip().lower() != norm_split:
            raise err_cls(
                f"Split mismatch in {purpose}: expected '{norm_split}', got '{rec.split}' ({rec.image_path})."
            )
        if rec.is_anomalous or rec.mask_path is not None:
            raise err_cls(
                f"Protocol violation in {purpose}: defective sample rejected ('{rec.image_path}')."
            )
        if rec.image_path in seen_paths or rec.image_sha256 in seen_shas:
            raise err_cls(
                f"Duplicate image detected in {purpose} ({norm_cat}): '{rec.image_path}'."
            )
        seen_paths.add(rec.image_path)
        seen_shas.add(rec.image_sha256)


def verify_train_val_disjoint_records(
    train_records: Sequence[ManifestRecord],
    val_records: Sequence[ManifestRecord],
) -> None:
    """Verifies zero path and SHA-256 overlap between training and calibration normal records."""
    tr_paths = {r.image_path for r in train_records}
    va_paths = {r.image_path for r in val_records}
    overlap_paths = tr_paths & va_paths
    if overlap_paths:
        raise InvalidCalibrationDataError(
            f"Train/calibration path overlap detected ({len(overlap_paths)}): {sorted(overlap_paths)[:3]}"
        )

    tr_shas = {r.image_sha256 for r in train_records}
    va_shas = {r.image_sha256 for r in val_records}
    overlap_shas = tr_shas & va_shas
    if overlap_shas:
        raise InvalidCalibrationDataError(
            f"Train/calibration SHA-256 overlap detected ({len(overlap_shas)})."
        )


class _ProtocolBNormalDataset(Dataset):
    """Deterministic normal-only dataset yielding preprocessed tensors and metadata."""

    def __init__(
        self,
        records: Sequence[ManifestRecord],
        dataset_root: Union[str, Path],
        *,
        preprocessor: Optional[ImagePreprocessor] = None,
    ) -> None:
        self.records = tuple(records)
        self.dataset_root = Path(dataset_root)
        self.preprocessor = preprocessor or ImagePreprocessor(ImagePreprocessConfig(target_size=(256, 256)))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        prep = self.preprocessor.preprocess(self.dataset_root / rec.image_path)
        return {
            "image": prep.tensor,
            "category": rec.category,
            "is_anomalous": rec.is_anomalous,
            "image_path": rec.image_path,
            "image_sha256": rec.image_sha256,
        }


def fit_protocol_b_patchcore_model(
    category: str,
    train_records: Sequence[ManifestRecord],
    dataset_root: Union[str, Path],
    *,
    train_manifest_sha256: str = "",
    sampling_ratio: float = 0.01,
    chunk_size: int = 256,
    scoring_strategy: str = "max",
    random_state: int = 42,
    batch_size: int = 16,
    pretrained: bool = True,
    device: Optional[Union[str, torch.device]] = None,
    preprocessor: Optional[ImagePreprocessor] = None,
) -> PatchCoreModel:
    """Fits a category-isolated PatchCoreModel strictly on Protocol B normal training samples."""
    norm_cat = category.strip().lower()
    verify_normal_records_isolated(
        train_records, expected_category=norm_cat, expected_split="train", purpose="training"
    )
    set_patchcore_deterministic_seed(random_state)

    ds = _ProtocolBNormalDataset(train_records, dataset_root, preprocessor=preprocessor)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = PatchCoreModel(
        category=norm_cat,
        pretrained=pretrained,
        sampling_ratio=sampling_ratio,
        chunk_size=chunk_size,
        scoring_strategy=scoring_strategy,
        random_state=random_state,
        device=device,
    )
    model.fit(loader)

    model.memory_bank.update_metadata_extra(
        {
            "protocol": EXPECTED_PROTOCOL_B_NAME,
            "train_split": "train",
            "train_manifest_sha256": train_manifest_sha256,
            "random_state": int(random_state),
            "source_image_paths": [r.image_path for r in train_records],
            "source_image_sha256s": [r.image_sha256 for r in train_records],
        }
    )
    return model


def calibrate_protocol_b_patchcore(
    models: Dict[str, PatchCoreModel],
    val_records_by_cat: Dict[str, Sequence[ManifestRecord]],
    dataset_root: Union[str, Path],
    *,
    train_records_by_cat: Optional[Dict[str, Sequence[ManifestRecord]]] = None,
    val_manifest_sha256: str = "",
    val_manifest_path: str = "",
    model_artifact_paths: Optional[Dict[str, Union[str, Path]]] = None,
    memory_bank_paths: Optional[Dict[str, Union[str, Path]]] = None,
    config: Optional[CalibrationConfig] = None,
    preprocessor: Optional[ImagePreprocessor] = None,
) -> CalibrationResult:
    """Calibrates PatchCore thresholds strictly on Protocol B validation normal samples."""
    calibrator = PatchCoreThresholdCalibrator(config=config or CalibrationConfig())
    prep = preprocessor or ImagePreprocessor(ImagePreprocessConfig(target_size=(256, 256)))
    root = Path(dataset_root)

    category_thresholds: Dict[str, CategoryThreshold] = {}
    scores_by_category: Dict[str, List[float]] = {}
    provenance_by_category: Dict[str, Dict[str, Any]] = {}

    for cat in sorted(val_records_by_cat.keys()):
        norm_cat = cat.strip().lower()
        if norm_cat not in models:
            raise InvalidCalibrationDataError(f"Missing PatchCoreModel for category '{norm_cat}'.")
        model = models[norm_cat]
        if not model.is_fitted or model.category != norm_cat:
            raise InvalidCalibrationDataError(
                f"Model for '{norm_cat}' is unfitted or has mismatched category '{model.category}'."
            )

        val_recs = val_records_by_cat[cat]
        verify_normal_records_isolated(
            val_recs, expected_category=norm_cat, expected_split="val", purpose="calibration"
        )
        if train_records_by_cat and norm_cat in train_records_by_cat:
            verify_train_val_disjoint_records(train_records_by_cat[norm_cat], val_recs)

        scores: List[float] = []
        with torch.no_grad():
            for rec in val_recs:
                p_img = prep.preprocess(root / rec.image_path)
                pred = model.predict(p_img.tensor.unsqueeze(0).to(model.device))
                scores.append(pred.image_score)

        scores_by_category[norm_cat] = scores
        model_sha = (
            compute_file_sha256(model_artifact_paths[norm_cat])
            if model_artifact_paths and norm_cat in model_artifact_paths
            else None
        )
        bank_sha = (
            compute_file_sha256(memory_bank_paths[norm_cat])
            if memory_bank_paths and norm_cat in memory_bank_paths
            else None
        )

        thresh = calibrator.compute_threshold_from_scores(
            category=norm_cat,
            scores=scores,
            model_artifact_sha256=model_sha,
        )
        category_thresholds[norm_cat] = thresh
        provenance_by_category[norm_cat] = {
            "model_artifact_sha256": model_sha,
            "memory_bank_sha256": bank_sha,
            "calibration_image_paths": [r.image_path for r in val_recs],
            "calibration_image_sha256s": [r.image_sha256 for r in val_recs],
        }

    return CalibrationResult(
        calibration_id="patchcore_protocol_b_val_calibration",
        calibrated_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        dataset_split="val",
        protocol=EXPECTED_PROTOCOL_B_NAME,
        config=calibrator.config,
        category_thresholds=category_thresholds,
        metadata={
            "source_manifest": str(val_manifest_path),
            "val_manifest_sha256": val_manifest_sha256,
            "total_calibration_images": sum(t.num_calibration_samples for t in category_thresholds.values()),
            "nominal_fpr_target": calibrator.config.nominal_fpr_target,
            "quantile_method": calibrator.config.quantile_method,
            "scores_by_category": scores_by_category,
            "provenance_by_category": provenance_by_category,
        },
    )


def load_protocol_b_calibration(
    path: Union[str, Path],
    *,
    expected_model_sha256s: Optional[Dict[str, str]] = None,
    require_all_approved: bool = True,
) -> CalibrationResult:
    """Loads and validates a Protocol B PatchCore calibration artifact (rejects Protocol A files)."""
    res = CalibrationResult.load_json(path, require_all_approved=require_all_approved)
    if res.protocol.strip().lower() != EXPECTED_PROTOCOL_B_NAME:
        raise InvalidCalibrationDataError(
            f"Calibration protocol mismatch in '{path}': expected '{EXPECTED_PROTOCOL_B_NAME}', "
            f"got '{res.protocol}'. Refusing Protocol A fallback."
        )
    if res.dataset_split.strip().lower() != "val":
        raise InvalidCalibrationDataError(
            f"Calibration dataset_split must be 'val', got '{res.dataset_split}' in '{path}'."
        )
    if expected_model_sha256s:
        for cat, exp_sha in expected_model_sha256s.items():
            norm_cat = cat.strip().lower()
            entry = res.category_thresholds.get(norm_cat)
            if entry is None:
                raise InvalidCalibrationDataError(
                    f"Missing threshold entry for '{norm_cat}' in '{path}'."
                )
            if not entry.model_artifact_sha256 or entry.model_artifact_sha256 != exp_sha:
                raise InvalidCalibrationDataError(
                    f"Model SHA-256 mismatch in calibration '{path}' for '{norm_cat}': "
                    f"expected {exp_sha}, got {entry.model_artifact_sha256!r}."
                )
    return res
