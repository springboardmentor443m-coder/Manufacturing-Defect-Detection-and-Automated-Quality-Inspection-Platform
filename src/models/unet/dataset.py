"""VisionInspect AI - Category-Isolated Protocol B Dataset & DataLoader Pipeline.

Provides strict category-isolated manifest validation, supervised image-mask dataset loading,
and worker-seeded deterministic DataLoader construction for U-Net training and evaluation.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.dataset.manifest import ManifestRecord
from src.preprocessing.augmentation import AugmentationConfig, SynchronizedAugmentor
from src.preprocessing.mask_processor import MaskPreprocessConfig, MaskProcessor
from src.preprocessing.preprocessor import ImagePreprocessConfig, ImagePreprocessor

from .config import (
    APPROVED_CATEGORIES,
    CategoryMismatchError,
    ManifestValidationError,
    validate_category,
)

logger = logging.getLogger(__name__)

EXPECTED_PROTOCOL_B_NAME: str = "protocol_b_supervised_unet"

REQUIRED_RECORD_FIELDS: Tuple[str, ...] = (
    "image_path",
    "mask_path",
    "category",
    "split",
    "defect_type",
    "is_anomalous",
    "image_width",
    "image_height",
    "image_format",
    "file_size_bytes",
    "image_sha256",
    "validation_status",
)


@dataclass(frozen=True)
class ManifestLoadResult:
    """Validated Protocol B manifest records and provenance metadata."""

    manifest_path: str
    manifest_sha256: str
    split_name: str
    protocol: str
    seed: int
    records: Tuple[ManifestRecord, ...]
    category_filter: Optional[str] = None


def _compute_file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def load_protocol_b_manifest(
    manifest_path: Union[str, Path],
    expected_category: Optional[str] = None,
    expected_split: Optional[str] = None,
    *,
    filter_by_category: bool = True,
    check_duplicates: bool = True,
) -> ManifestLoadResult:
    """Loads, validates, and optionally category-isolates a Protocol B JSON manifest.

    Args:
        manifest_path: Path to train_manifest.json, val_manifest.json, or test_manifest.json.
        expected_category: Optional category ('bottle', 'metal_nut', 'tile').
        expected_split: Optional expected split_name ('train', 'val', 'test').
        filter_by_category: If True and expected_category is set, filters multi-category
            Protocol B manifests to only expected_category. If False, raises
            CategoryMismatchError on any record from another category.
        check_duplicates: If True, rejects duplicate image_path or image_sha256 entries.

    Returns:
        ManifestLoadResult with validated ManifestRecord tuple and manifest SHA-256.
    """
    p = Path(manifest_path)
    if not p.is_file():
        raise FileNotFoundError(f"Manifest file not found: {p}")

    norm_expected_cat = validate_category(expected_category) if expected_category is not None else None

    try:
        raw_text = p.read_text(encoding="utf-8")
        data = json.loads(raw_text)
    except Exception as e:
        raise ManifestValidationError(f"Failed to parse JSON manifest '{p}': {e}") from e

    if not isinstance(data, dict):
        raise ManifestValidationError(f"Manifest '{p}' must decode to a JSON object.")

    protocol = data.get("protocol")
    if protocol != EXPECTED_PROTOCOL_B_NAME:
        raise ManifestValidationError(
            f"Manifest '{p}' protocol must be '{EXPECTED_PROTOCOL_B_NAME}', got {protocol!r}."
        )

    split_name = data.get("split_name")
    if not isinstance(split_name, str) or not split_name.strip():
        raise ManifestValidationError(f"Manifest '{p}' is missing non-empty 'split_name'.")
    norm_split = split_name.strip().lower()
    if expected_split is not None and norm_split != expected_split.strip().lower():
        raise ManifestValidationError(
            f"Manifest split mismatch for '{p}': expected '{expected_split}', got '{split_name}'."
        )

    raw_records = data.get("records")
    if not isinstance(raw_records, list) or not raw_records:
        raise ManifestValidationError(f"Manifest '{p}' must contain a non-empty 'records' list.")

    seen_paths: set[str] = set()
    seen_hashes: set[str] = set()
    parsed_records: List[ManifestRecord] = []

    for idx, rec in enumerate(raw_records):
        if not isinstance(rec, dict):
            raise ManifestValidationError(f"Record {idx} in '{p}' is not a JSON object.")

        missing = [k for k in REQUIRED_RECORD_FIELDS if k not in rec]
        if missing:
            raise ManifestValidationError(
                f"Record {idx} in '{p}' is missing required fields: {missing}"
            )

        raw_cat = rec["category"]
        if not isinstance(raw_cat, str) or raw_cat.strip().lower() not in APPROVED_CATEGORIES:
            raise ManifestValidationError(
                f"Record {idx} in '{p}' has unapproved category '{raw_cat}'."
            )
        rec_cat = raw_cat.strip().lower()

        img_path = rec["image_path"]
        if not isinstance(img_path, str) or not img_path.strip():
            raise ManifestValidationError(f"Record {idx} in '{p}' has invalid 'image_path'.")

        is_anom = rec["is_anomalous"]
        if not isinstance(is_anom, bool):
            raise ManifestValidationError(
                f"Record {idx} in '{p}' field 'is_anomalous' must be boolean, got {is_anom!r}."
            )

        mask_path = rec["mask_path"]
        if not is_anom and mask_path is not None:
            raise ManifestValidationError(
                f"Normal record '{img_path}' in '{p}' must have mask_path=None, got {mask_path!r}."
            )
        if is_anom and (not isinstance(mask_path, str) or not mask_path.strip()):
            raise ManifestValidationError(
                f"Anomalous record '{img_path}' in '{p}' must have a non-empty 'mask_path'."
            )

        rec_split = str(rec["split"]).strip().lower()
        if rec_split != norm_split:
            raise ManifestValidationError(
                f"Record '{img_path}' in '{p}' has split='{rec_split}', expected '{norm_split}'."
            )

        sha = str(rec["image_sha256"]).strip()
        if not sha:
            raise ManifestValidationError(f"Record '{img_path}' in '{p}' has empty 'image_sha256'.")

        if check_duplicates:
            if img_path in seen_paths:
                raise ManifestValidationError(
                    f"Duplicate image_path detected in '{p}': '{img_path}'."
                )
            if sha in seen_hashes:
                raise ManifestValidationError(
                    f"Duplicate image_sha256 detected in '{p}': '{sha}' (image '{img_path}')."
                )
            seen_paths.add(img_path)
            seen_hashes.add(sha)

        if norm_expected_cat is not None and rec_cat != norm_expected_cat:
            if not filter_by_category:
                raise CategoryMismatchError(
                    f"Category isolation violation in '{p}': expected '{norm_expected_cat}', "
                    f"found '{rec_cat}' ({img_path})."
                )
            continue

        parsed_records.append(
            ManifestRecord(
                image_path=img_path,
                mask_path=mask_path,
                category=rec_cat,
                split=rec_split,
                defect_type=str(rec["defect_type"]),
                is_anomalous=is_anom,
                image_width=int(rec["image_width"]),
                image_height=int(rec["image_height"]),
                image_format=str(rec["image_format"]),
                file_size_bytes=int(rec["file_size_bytes"]),
                image_sha256=sha,
                validation_status=str(rec["validation_status"]),
            )
        )

    if not parsed_records:
        raise ManifestValidationError(
            f"Manifest '{p}' yielded zero records"
            + (f" for category '{norm_expected_cat}'." if norm_expected_cat else ".")
        )

    return ManifestLoadResult(
        manifest_path=str(p),
        manifest_sha256=_compute_file_sha256(p),
        split_name=norm_split,
        protocol=protocol,
        seed=int(data.get("seed", 42)),
        records=tuple(parsed_records),
        category_filter=norm_expected_cat,
    )


def verify_splits_disjoint(
    train_records: Sequence[ManifestRecord],
    val_records: Sequence[ManifestRecord],
    test_records: Optional[Sequence[ManifestRecord]] = None,
) -> None:
    """Verifies zero overlap in both image_path and image_sha256 across splits."""
    splits: List[Tuple[str, Sequence[ManifestRecord]]] = [
        ("train", train_records),
        ("val", val_records),
    ]
    if test_records is not None:
        splits.append(("test", test_records))

    for i in range(len(splits)):
        name_a, recs_a = splits[i]
        paths_a = {r.image_path for r in recs_a}
        shas_a = {r.image_sha256 for r in recs_a}
        for j in range(i + 1, len(splits)):
            name_b, recs_b = splits[j]
            paths_b = {r.image_path for r in recs_b}
            shas_b = {r.image_sha256 for r in recs_b}

            path_overlap = paths_a & paths_b
            if path_overlap:
                raise ManifestValidationError(
                    f"Data leakage: {len(path_overlap)} overlapping image_path(s) between "
                    f"{name_a} and {name_b}: {sorted(path_overlap)[:3]}"
                )
            sha_overlap = shas_a & shas_b
            if sha_overlap:
                raise ManifestValidationError(
                    f"Data leakage: {len(sha_overlap)} overlapping image_sha256(s) between "
                    f"{name_a} and {name_b}"
                )


class UNetCategoryDataset(Dataset):
    """Category-isolated supervised U-Net dataset enforcing strict image-mask integrity."""

    def __init__(
        self,
        records: Sequence[ManifestRecord],
        dataset_root: Union[str, Path],
        expected_category: str,
        *,
        preprocessor: Optional[ImagePreprocessor] = None,
        mask_processor: Optional[MaskProcessor] = None,
        augmentor: Optional[SynchronizedAugmentor] = None,
        is_train: bool = False,
        seed: int = 42,
        validate_paths: bool = True,
    ) -> None:
        self.expected_category: str = validate_category(expected_category)
        self.dataset_root: Path = Path(dataset_root)
        if not self.dataset_root.is_dir():
            raise FileNotFoundError(f"Dataset root directory does not exist: {self.dataset_root}")

        if not records:
            raise ManifestValidationError(
                f"Cannot construct UNetCategoryDataset[{self.expected_category}] from empty records."
            )

        validated: List[ManifestRecord] = []
        for rec in records:
            rec_cat = rec.category.strip().lower() if isinstance(rec.category, str) else ""
            if rec_cat != self.expected_category:
                raise CategoryMismatchError(
                    f"UNetCategoryDataset[{self.expected_category}] rejected record from "
                    f"category '{rec.category}' ({rec.image_path})."
                )
            if not rec.is_anomalous and rec.mask_path is not None:
                raise ManifestValidationError(
                    f"Normal sample '{rec.image_path}' must have mask_path=None, got {rec.mask_path!r}."
                )
            if rec.is_anomalous and not rec.mask_path:
                raise ManifestValidationError(
                    f"Defective sample '{rec.image_path}' is missing required mask_path."
                )

            if validate_paths:
                img_abs = self.dataset_root / rec.image_path
                if not img_abs.is_file():
                    raise FileNotFoundError(f"Dataset image file not found: {img_abs}")
                if rec.mask_path is not None:
                    mask_abs = self.dataset_root / rec.mask_path
                    if not mask_abs.is_file():
                        raise FileNotFoundError(f"Ground-truth mask file not found: {mask_abs}")

            validated.append(rec)

        self.records: Tuple[ManifestRecord, ...] = tuple(validated)
        self.preprocessor: ImagePreprocessor = preprocessor or ImagePreprocessor(
            ImagePreprocessConfig(target_size=(256, 256))
        )
        self.mask_processor: MaskProcessor = mask_processor or MaskProcessor(
            MaskPreprocessConfig(target_size=(256, 256))
        )
        self.is_train: bool = bool(is_train)
        self.seed: int = int(seed)
        self._worker_rng: random.Random = random.Random(self.seed)

        if self.is_train:
            if augmentor is not None:
                if augmentor.category and augmentor.category.strip().lower() != self.expected_category:
                    raise CategoryMismatchError(
                        f"Augmentor category '{augmentor.category}' mismatches dataset '{self.expected_category}'."
                    )
                self.augmentor: Optional[SynchronizedAugmentor] = augmentor
            else:
                self.augmentor = SynchronizedAugmentor(
                    config=AugmentationConfig(normalized_input=True),
                    category=self.expected_category,
                    seed=self.seed,
                )
        else:
            # Never allow training augmentation on val/test datasets
            self.augmentor = None

    def set_worker_seed(self, worker_seed: int) -> None:
        """Sets worker-local RNG for deterministic DataLoader multiprocessing."""
        self._worker_rng = random.Random(int(worker_seed))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        rec = self.records[idx]
        img_abs = self.dataset_root / rec.image_path

        prep_img = self.preprocessor.preprocess(img_abs)
        img_tensor = prep_img.tensor
        orig_size = prep_img.original_size

        mask_abs = (self.dataset_root / rec.mask_path) if rec.mask_path else None
        prep_mask = self.mask_processor.process_mask(
            mask_input=mask_abs,
            expected_image_size=orig_size,
        )
        mask_tensor = prep_mask.tensor

        # Double-verify spatial alignment & normal zero-mask invariant
        if img_tensor.shape[-2:] != mask_tensor.shape[-2:]:
            raise ValueError(
                f"Image-mask spatial mismatch after preprocessing: {tuple(img_tensor.shape)} vs {tuple(mask_tensor.shape)}"
            )
        if not rec.is_anomalous and torch.count_nonzero(mask_tensor).item() != 0:
            raise ValueError(f"Normal image '{rec.image_path}' produced non-zero mask!")

        # Strictly augment training samples only using worker-local RNG
        if self.is_train and self.augmentor is not None:
            img_tensor, aug_mask = self.augmentor.transform(
                img_tensor, mask_tensor, rng=self._worker_rng
            )
            if aug_mask is not None:
                mask_tensor = aug_mask

        return {
            "image": img_tensor,                      # (3, 256, 256), float32
            "mask": mask_tensor,                      # (1, 256, 256), float32 in {0.0, 1.0}
            "category": rec.category,
            "defect_type": rec.defect_type,
            "is_anomalous": rec.is_anomalous,
            "original_size": orig_size,
            "image_path": rec.image_path,
            "mask_path": rec.mask_path or "",         # DataLoader default_collate cannot collate None
        }


class _SeededWorkerInit:
    """Picklable worker_init_fn functor for Windows/POSIX DataLoader multiprocessing."""

    def __init__(self, base_seed: int) -> None:
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        worker_seed = (self.base_seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None and isinstance(worker_info.dataset, UNetCategoryDataset):
            worker_info.dataset.set_worker_seed(worker_seed)


def create_category_dataloader(
    dataset: UNetCategoryDataset,
    *,
    batch_size: int = 8,
    shuffle: bool = False,
    num_workers: int = 0,
    seed: int = 42,
    pin_memory: bool = False,
    drop_last: bool = False,
) -> DataLoader:
    """Creates a reproducible DataLoader with explicit Generator and worker-local RNG seeding."""
    if not isinstance(dataset, UNetCategoryDataset):
        raise TypeError(f"Expected UNetCategoryDataset, got {type(dataset).__name__}")

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        generator=generator,
        worker_init_fn=_SeededWorkerInit(seed) if num_workers > 0 else None,
        persistent_workers=False,
    )


class UNetCategoryDataModule:
    """Category-isolated Protocol B DataModule encapsulating train and validation loaders."""

    DEFAULT_MANIFEST_DIR: Path = Path("data/splits/protocol_b_supervised_unet")
    DEFAULT_DATASET_ROOT: Path = Path("data/raw/mvtec_ad")

    def __init__(
        self,
        category: str,
        *,
        dataset_root: Union[str, Path] = DEFAULT_DATASET_ROOT,
        train_manifest_path: Optional[Union[str, Path]] = None,
        val_manifest_path: Optional[Union[str, Path]] = None,
        batch_size: int = 8,
        num_workers: int = 0,
        seed: int = 42,
        augmentor: Optional[SynchronizedAugmentor] = None,
        pin_memory: bool = False,
    ) -> None:
        self.category: str = validate_category(category)
        self.dataset_root: Path = Path(dataset_root)
        self.batch_size: int = int(batch_size)
        self.num_workers: int = int(num_workers)
        self.seed: int = int(seed)
        self.pin_memory: bool = bool(pin_memory)

        t_path = Path(train_manifest_path) if train_manifest_path else self.DEFAULT_MANIFEST_DIR / "train_manifest.json"
        v_path = Path(val_manifest_path) if val_manifest_path else self.DEFAULT_MANIFEST_DIR / "val_manifest.json"

        train_res = load_protocol_b_manifest(
            t_path, expected_category=self.category, expected_split="train", filter_by_category=True
        )
        val_res = load_protocol_b_manifest(
            v_path, expected_category=self.category, expected_split="val", filter_by_category=True
        )
        verify_splits_disjoint(train_res.records, val_res.records)

        self.train_manifest_sha256: str = train_res.manifest_sha256
        self.val_manifest_sha256: str = val_res.manifest_sha256

        self.train_dataset = UNetCategoryDataset(
            records=train_res.records,
            dataset_root=self.dataset_root,
            expected_category=self.category,
            augmentor=augmentor,
            is_train=True,
            seed=self.seed,
        )
        self.val_dataset = UNetCategoryDataset(
            records=val_res.records,
            dataset_root=self.dataset_root,
            expected_category=self.category,
            augmentor=None,
            is_train=False,
            seed=self.seed,
        )

    def train_dataloader(self, shuffle: bool = True) -> DataLoader:
        """Returns deterministic category-isolated training DataLoader."""
        return create_category_dataloader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
            seed=self.seed,
            pin_memory=self.pin_memory,
        )

    def val_dataloader(self) -> DataLoader:
        """Returns deterministic, unaugmented category-isolated validation DataLoader."""
        return create_category_dataloader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            seed=self.seed,
            pin_memory=self.pin_memory,
        )

    def build_test_dataloader(
        self,
        test_manifest_path: Optional[Union[str, Path]] = None,
    ) -> Tuple[DataLoader, str]:
        """Explicitly builds category-isolated test DataLoader for final frozen evaluation only."""
        tst_path = Path(test_manifest_path) if test_manifest_path else self.DEFAULT_MANIFEST_DIR / "test_manifest.json"
        test_res = load_protocol_b_manifest(
            tst_path, expected_category=self.category, expected_split="test", filter_by_category=True
        )
        verify_splits_disjoint(self.train_dataset.records, self.val_dataset.records, test_res.records)
        test_ds = UNetCategoryDataset(
            records=test_res.records,
            dataset_root=self.dataset_root,
            expected_category=self.category,
            augmentor=None,
            is_train=False,
            seed=self.seed,
        )
        loader = create_category_dataloader(
            test_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            seed=self.seed,
            pin_memory=self.pin_memory,
        )
        return loader, test_res.manifest_sha256
