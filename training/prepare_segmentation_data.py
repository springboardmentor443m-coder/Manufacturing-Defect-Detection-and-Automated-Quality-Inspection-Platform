"""Build an exploratory train, validation, and test list for bottle segmentation.

The 63 labeled images are the original MVTec bottle test images. This script
only reads them and writes a JSON file list inside this project. It does not
copy, rename, move, or edit the dataset.

The saved split is an internal experiment. It is not an official MVTec AD
benchmark, and scores on its test list must not be reported as untouched
official MVTec test performance.

Run this with the project virtual environment:

    .\\.venv\\Scripts\\python.exe training\\prepare_segmentation_data.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.bottle_data import (
    SEED,
    DataError,
    bottle_root,
    expected_mask_path,
    list_images,
    read_dataset_root,
)

# About 60% train, 20% validation, 20% test.
# The second fraction is applied to the images that remain after the test split:
# 0.25 * 0.80 = 0.20 of the full set.
TEST_FRACTION = 0.20
VALIDATION_FRACTION_OF_REMAINING = 0.25

DEFECT_TYPES = ("broken_large", "broken_small", "contamination")
OUTPUT_PATH = PROJECT_ROOT / "results" / "segmentation" / "split.json"

EXPLORATORY_NOTE = (
    "Exploratory internal split of the 63 labeled MVTec bottle test images. "
    "This is not an official MVTec AD benchmark split. "
    "Do not report metrics on this test list as untouched official MVTec test performance. "
    "The original dataset files were only read and were not copied or modified."
)


class SplitError(RuntimeError):
    """The segmentation file list could not be built safely."""


def relative_path(path: Path, category_root: Path) -> str:
    """Path inside the bottle folder, using forward slashes."""
    return path.resolve().relative_to(category_root.resolve()).as_posix()


def verify_binary_mask(image_path: Path, mask_path: Path) -> tuple[int, int]:
    """Check that the mask matches the image and uses only 0 and 255.

    Both values must appear: 0 is background and 255 is the defect.
    The files are opened for reading only.
    """
    try:
        with Image.open(image_path) as image:
            image_size = image.size
    except (OSError, UnidentifiedImageError) as exc:
        raise SplitError(f"Could not read image: {image_path}") from exc

    try:
        with Image.open(mask_path) as mask:
            mask_size = mask.size
            values = np.unique(np.asarray(mask.convert("L")))
    except (OSError, UnidentifiedImageError) as exc:
        raise SplitError(f"Could not read mask: {mask_path}") from exc

    if image_size != mask_size:
        raise SplitError(
            f"Image and mask sizes differ for {image_path.name}: "
            f"image {image_size[0]}x{image_size[1]}, "
            f"mask {mask_size[0]}x{mask_size[1]}."
        )

    value_set = {int(value) for value in values.tolist()}
    if value_set != {0, 255}:
        raise SplitError(
            f"Mask {mask_path} is not a valid binary label. "
            f"Expected only pixel values 0 and 255, found {sorted(value_set)}."
        )
    return image_size


def collect_pairs(category_root: Path) -> list[dict]:
    """Pair every defective test image with its ground-truth mask."""
    pairs: list[dict] = []
    for defect_type in DEFECT_TYPES:
        image_dir = category_root / "test" / defect_type
        mask_dir = category_root / "ground_truth" / defect_type
        images = list_images(image_dir)
        masks = list_images(mask_dir)

        image_stems = {path.stem for path in images}
        mask_stems = set()
        for mask_path in masks:
            if not mask_path.name.endswith("_mask.png"):
                raise SplitError(
                    f"Unexpected mask name {mask_path.name}. "
                    "Expected the image name plus the _mask.png suffix."
                )
            mask_stems.add(mask_path.name[: -len("_mask.png")])

        missing_masks = sorted(image_stems - mask_stems)
        orphan_masks = sorted(mask_stems - image_stems)
        if missing_masks or orphan_masks:
            raise SplitError(
                f"{defect_type} images and masks do not match. "
                f"Images without masks: {missing_masks or 'none'}. "
                f"Masks without images: {orphan_masks or 'none'}."
            )

        for image_path in images:
            mask_path = expected_mask_path(image_path, category_root)
            if not mask_path.is_file():
                raise SplitError(
                    f"Missing ground-truth mask for {image_path}. Expected {mask_path}."
                )
            width, height = verify_binary_mask(image_path, mask_path)
            pairs.append(
                {
                    "defect_type": defect_type,
                    "image_name": image_path.name,
                    "mask_name": mask_path.name,
                    "width": width,
                    "height": height,
                    "image": str(image_path.resolve()),
                    "mask": str(mask_path.resolve()),
                    "image_relative": relative_path(image_path, category_root),
                    "mask_relative": relative_path(mask_path, category_root),
                }
            )
    return pairs


def stratified_split(pairs: list[dict]) -> dict[str, list[dict]]:
    """Split by defect type so each category appears in train, validation, and test."""
    labels = [pair["defect_type"] for pair in pairs]
    train_validation, test = train_test_split(
        pairs,
        test_size=TEST_FRACTION,
        random_state=SEED,
        shuffle=True,
        stratify=labels,
    )
    remaining_labels = [pair["defect_type"] for pair in train_validation]
    train, validation = train_test_split(
        train_validation,
        test_size=VALIDATION_FRACTION_OF_REMAINING,
        random_state=SEED,
        shuffle=True,
        stratify=remaining_labels,
    )

    def sort_key(pair: dict) -> tuple[str, str]:
        return (pair["defect_type"], pair["image_name"])

    return {
        "train": sorted(train, key=sort_key),
        "validation": sorted(validation, key=sort_key),
        "test": sorted(test, key=sort_key),
    }


def count_by_defect(pairs: list[dict]) -> dict[str, int]:
    counts = Counter(pair["defect_type"] for pair in pairs)
    return {defect_type: int(counts[defect_type]) for defect_type in DEFECT_TYPES}


def check_split(pairs: list[dict], splits: dict[str, list[dict]]) -> None:
    """Require full coverage, no shared images, and every defect type in every split."""
    assigned = [pair for group in splits.values() for pair in group]
    if len(assigned) != len(pairs):
        raise SplitError(
            f"Expected {len(pairs)} assigned images, found {len(assigned)}."
        )

    identities = [pair["image"] for pair in assigned]
    if len(identities) != len(set(identities)):
        raise SplitError("The same image appears in more than one split.")

    source_ids = {pair["image"] for pair in pairs}
    assigned_ids = set(identities)
    if source_ids != assigned_ids:
        raise SplitError("The splits do not contain exactly the collected image pairs.")

    for split_name, group in splits.items():
        present = {pair["defect_type"] for pair in group}
        missing = [defect_type for defect_type in DEFECT_TYPES if defect_type not in present]
        if missing:
            raise SplitError(
                f"The {split_name} split is missing defect categories: {', '.join(missing)}."
            )
        if any(pair["mask_name"] != f"{Path(pair['image_name']).stem}_mask.png" for pair in group):
            raise SplitError(f"A {split_name} pair does not use the _mask.png suffix.")


def build_report(dataset_root: Path, category_root: Path, pairs: list[dict], splits: dict[str, list[dict]]) -> dict:
    sizes = {(pair["width"], pair["height"]) for pair in pairs}
    return {
        "purpose": EXPLORATORY_NOTE,
        "official_mvtec_benchmark": False,
        "source": (
            "The labeled images are the defective images in the original MVTec bottle "
            "test set. Normal test images are excluded because they have no ground-truth masks."
        ),
        "dataset_root": str(dataset_root),
        "category_root": str(category_root),
        "seed": SEED,
        "split_method": (
            "Stratified shuffle split by defect type. "
            f"First hold out {TEST_FRACTION:.0%} as test, then hold out "
            f"{VALIDATION_FRACTION_OF_REMAINING:.0%} of the remainder as validation."
        ),
        "target_fractions": {
            "train": 0.60,
            "validation": 0.20,
            "test": 0.20,
        },
        "image_count": len(pairs),
        "image_sizes": [f"{width}x{height}" for width, height in sorted(sizes)],
        "mask_pixel_values": [0, 255],
        "counts_by_defect": count_by_defect(pairs),
        "counts_by_split": {name: len(group) for name, group in splits.items()},
        "counts_by_split_and_defect": {
            name: count_by_defect(group) for name, group in splits.items()
        },
        "dataset_modified": False,
        "splits": splits,
    }


def print_summary(report: dict) -> None:
    print(EXPLORATORY_NOTE)
    print()
    print(f"Images: {report['image_count']}")
    print(f"Seed: {report['seed']}")
    print(f"Output: {OUTPUT_PATH}")
    print()
    header = f"{'Split':<12} {'Total':>5}  " + "  ".join(f"{name:>14}" for name in DEFECT_TYPES)
    print(header)
    for split_name, total in report["counts_by_split"].items():
        by_defect = report["counts_by_split_and_defect"][split_name]
        counts = "  ".join(f"{by_defect[name]:>14}" for name in DEFECT_TYPES)
        print(f"{split_name:<12} {total:>5}  {counts}")


def main() -> None:
    try:
        dataset_root = read_dataset_root(PROJECT_ROOT)
        category_root = bottle_root(dataset_root)
    except DataError as exc:
        raise SplitError(str(exc)) from exc

    pairs = collect_pairs(category_root)
    if len(pairs) != 63:
        raise SplitError(f"Expected 63 defective bottle images, found {len(pairs)}.")

    # Stable order before the seeded shuffle, so the split does not depend on filesystem order.
    pairs.sort(key=lambda pair: (pair["defect_type"], pair["image_name"]))
    splits = stratified_split(pairs)
    check_split(pairs, splits)

    report = build_report(dataset_root, category_root, pairs, splits)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_summary(report)


if __name__ == "__main__":
    try:
        main()
    except SplitError as exc:
        print(f"Split preparation failed: {exc}", file=sys.stderr)
        sys.exit(1)
