"""Load the exploratory bottle segmentation split for U-Net training."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.bottle_data import (
    IMAGE_SIZE,
    SEED,
    build_transform,
    read_dataset_root,
)

SPLIT_NAMES = ("train", "validation", "test")
SPLIT_PATH = PROJECT_ROOT / "results" / "segmentation" / "split.json"


class SegmentationDataError(RuntimeError):
    """The segmentation split or a referenced image file cannot be used."""


def build_mask_transform() -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Resize(
                (IMAGE_SIZE, IMAGE_SIZE),
                interpolation=transforms.InterpolationMode.NEAREST,
            ),
            transforms.ToTensor(),
        ]
    )


def load_split_entries(split_path: Path | None = None) -> dict[str, list[dict]]:
    path = SPLIT_PATH if split_path is None else Path(split_path)
    if not path.is_file():
        raise SegmentationDataError(f"Segmentation split file not found: {path}")

    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise SegmentationDataError(
            f"Could not read segmentation split JSON: {path}"
        ) from exc

    splits = report.get("splits")
    if not isinstance(splits, dict):
        raise SegmentationDataError(f"{path} does not contain a splits object.")

    unknown = sorted(set(splits) - set(SPLIT_NAMES))
    missing = [name for name in SPLIT_NAMES if name not in splits]
    if unknown or missing:
        raise SegmentationDataError(
            f"Invalid split names. Missing: {missing}. Unexpected: {unknown}."
        )

    try:
        dataset_root = read_dataset_root(PROJECT_ROOT)
    except Exception as exc:
        raise SegmentationDataError(
            f"Could not locate the dataset. Check data/DATASET_LOCATION.txt. {exc}"
        ) from exc

    category_root = dataset_root / "bottle"
    if not category_root.is_dir():
        raise SegmentationDataError(f"Bottle dataset folder not found: {category_root}")

    entries: dict[str, list[dict]] = {}
    reported_counts = report.get("counts_by_split", {})

    for split_name in SPLIT_NAMES:
        group = splits[split_name]
        if not isinstance(group, list) or not group:
            raise SegmentationDataError(
                f"The {split_name} split is empty or not a list."
            )

        resolved_group = []
        for index, entry in enumerate(group):
            if not isinstance(entry, dict):
                raise SegmentationDataError(
                    f"{split_name} entry {index} is not an object."
                )

            image_relative = entry.get("image_relative")
            mask_relative = entry.get("mask_relative")

            if not isinstance(image_relative, str) or not image_relative:
                raise SegmentationDataError(
                    f"{split_name} entry {index} has no image_relative path."
                )
            if not isinstance(mask_relative, str) or not mask_relative:
                raise SegmentationDataError(
                    f"{split_name} entry {index} has no mask_relative path."
                )

            image_path = (category_root / image_relative).resolve()
            mask_path = (category_root / mask_relative).resolve()

            if not image_path.is_relative_to(category_root.resolve()):
                raise SegmentationDataError("Image path escapes the bottle dataset folder.")
            if not mask_path.is_relative_to(category_root.resolve()):
                raise SegmentationDataError("Mask path escapes the bottle dataset folder.")

            if not image_path.is_file():
                raise SegmentationDataError(
                    f"Missing image for {split_name} entry {index}: {image_path}"
                )
            if not mask_path.is_file():
                raise SegmentationDataError(
                    f"Missing mask for {split_name} entry {index}: {mask_path}"
                )

            resolved_group.append(
                {
                    **entry,
                    "_image_path": str(image_path),
                    "_mask_path": str(mask_path),
                }
            )

        if (
            isinstance(reported_counts, dict)
            and reported_counts.get(split_name) not in (None, len(group))
        ):
            raise SegmentationDataError(
                f"The {split_name} split count does not match the JSON entries."
            )

        entries[split_name] = resolved_group

    return entries


class SegmentationDataset(Dataset):
    """RGB bottle images and binary defect masks for one split."""

    def __init__(self, entries: list[dict], split_name: str) -> None:
        if split_name not in SPLIT_NAMES:
            raise SegmentationDataError(f"Unknown split name: {split_name}")
        if not entries:
            raise SegmentationDataError(f"The {split_name} split has no samples.")

        self.split_name = split_name
        self.entries = list(entries)
        self.paths = [
            (Path(entry["_image_path"]), Path(entry["_mask_path"]))
            for entry in self.entries
        ]
        self.image_transform = build_transform()
        self.mask_transform = build_mask_transform()

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.paths[index]

        try:
            with Image.open(image_path) as image:
                image_tensor = self.image_transform(image.convert("RGB"))
            with Image.open(mask_path) as mask:
                mask_tensor = self.mask_transform(mask.convert("L"))
        except (OSError, UnidentifiedImageError) as exc:
            raise SegmentationDataError(
                f"Could not read image or mask: {image_path}, {mask_path}"
            ) from exc

        binary_mask = (mask_tensor > 0.5).to(dtype=torch.float32)
        if binary_mask.ndim == 2:
            binary_mask = binary_mask.unsqueeze(0)

        if tuple(image_tensor.shape) != (3, IMAGE_SIZE, IMAGE_SIZE):
            raise SegmentationDataError("Unexpected image tensor shape.")
        if tuple(binary_mask.shape) != (1, IMAGE_SIZE, IMAGE_SIZE):
            raise SegmentationDataError("Unexpected mask tensor shape.")

        values = set(torch.unique(binary_mask).tolist())
        if not values or not values <= {0.0, 1.0}:
            raise SegmentationDataError("Mask must contain only 0.0 and 1.0.")

        return image_tensor, binary_mask


def create_segmentation_datasets(
    split_path: Path | None = None,
) -> dict[str, SegmentationDataset]:
    entries = load_split_entries(split_path)
    return {
        name: SegmentationDataset(group, name)
        for name, group in entries.items()
    }


def create_segmentation_dataloaders(
    batch_size: int = 4,
    split_path: Path | None = None,
) -> dict[str, DataLoader]:
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise SegmentationDataError("batch_size must be a positive integer.")

    datasets = create_segmentation_datasets(split_path)
    loaders = {}

    for split_name, dataset in datasets.items():
        generator = None
        shuffle = split_name == "train"

        if shuffle:
            generator = torch.Generator()
            generator.manual_seed(SEED)

        loaders[split_name] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=shuffle,
            num_workers=0,
            pin_memory=False,
            generator=generator,
        )

    return loaders


def run_sample_test() -> None:
    from ML.unet import UNet

    datasets = create_segmentation_datasets()
    model = UNet().eval()

    for split_name, dataset in datasets.items():
        image, mask = dataset[0]

        with torch.inference_mode():
            logits = model(image.unsqueeze(0))

        if tuple(logits.shape) != (1, 1, IMAGE_SIZE, IMAGE_SIZE):
            raise SegmentationDataError(
                f"Unexpected U-Net output shape for {split_name}."
            )

        print(
            f"{split_name}: samples={len(dataset)}, "
            f"image={tuple(image.shape)}, mask={tuple(mask.shape)}"
        )

    print("Segmentation sample test passed.")


if __name__ == "__main__":
    try:
        run_sample_test()
    except SegmentationDataError as exc:
        print(f"Segmentation data test failed: {exc}", file=sys.stderr)
        sys.exit(1)