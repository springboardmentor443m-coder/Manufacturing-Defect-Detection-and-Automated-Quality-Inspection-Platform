"""Bottle image paths, the approved train/validation split, and shared settings.

The original dataset is only read. Nothing in this module copies or edits it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms

IMAGE_SIZE = 128
SEED = 42
VAL_RATIO = 0.2
TRAIN_GOOD_COUNT = 209
FIT_COUNT = 167
VAL_COUNT = 42
TEST_TOTAL_COUNT = 83
THRESHOLD_PERCENTILE = 95
COMPARISONS_PER_FOLDER = 2
CATEGORY = "bottle"

# Counts recorded by the dataset audit for bottle.
EXPECTED_TEST_COUNTS = {
    "broken_large": 20,
    "broken_small": 22,
    "contamination": 21,
    "good": 20,
}

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class DataError(RuntimeError):
    """A problem in the dataset path, split, or required image files."""


def project_root() -> Path:
    """Return the VisionInspect-AI folder that contains ML and training."""
    return Path(__file__).resolve().parent.parent


def read_dataset_root(root: Path | None = None) -> Path:
    """Read the dataset folder from data/DATASET_LOCATION.txt."""
    project = project_root() if root is None else root
    location_file = project / "data" / "DATASET_LOCATION.txt"
    if not location_file.is_file():
        raise DataError(f"Dataset location file not found: {location_file}")

    dataset_path: Path | None = None
    for raw_line in location_file.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip().strip('"')
        if not line or line.startswith("#"):
            continue
        dataset_path = Path(line)
        break

    if dataset_path is None:
        raise DataError(f"No dataset path is written in {location_file}")
    if not dataset_path.is_dir():
        raise DataError(
            f"The dataset folder listed in {location_file} does not exist: {dataset_path}"
        )
    return dataset_path.resolve()


def bottle_root(dataset_root: Path) -> Path:
    folder = dataset_root / CATEGORY
    if not folder.is_dir():
        raise DataError(f"Bottle category folder not found: {folder}")
    return folder


def build_transform() -> transforms.Compose:
    """Resize to 128x128 and scale pixel values from 0 to 1."""
    return transforms.Compose(
        [
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE), antialias=True),
            transforms.ToTensor(),
        ]
    )


def model_checkpoint_path(root: Path | None = None) -> Path:
    project = project_root() if root is None else root
    return project / "models" / "bottle_autoencoder.pt"


def training_log_path(root: Path | None = None) -> Path:
    project = project_root() if root is None else root
    return project / "results" / "bottle" / "training_log.csv"


def metrics_json_path(root: Path | None = None) -> Path:
    project = project_root() if root is None else root
    return project / "results" / "bottle" / "metrics.json"


def metrics_text_path(root: Path | None = None) -> Path:
    project = project_root() if root is None else root
    return project / "results" / "bottle" / "metrics.txt"


def comparisons_dir(root: Path | None = None) -> Path:
    project = project_root() if root is None else root
    return project / "results" / "bottle" / "comparisons"


def list_images(folder: Path) -> list[Path]:
    """List image files in one folder. Nested files are reported as an error."""
    if not folder.is_dir():
        raise DataError(f"Image folder not found: {folder}")

    subfolders = sorted(path.name for path in folder.iterdir() if path.is_dir())
    if subfolders:
        raise DataError(
            f"Unexpected subfolders in {folder}: {', '.join(subfolders)}. "
            "Images must sit directly in this folder."
        )

    images: list[Path] = []
    other_files: list[str] = []
    for path in folder.iterdir():
        if not path.is_file():
            continue
        if path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
        else:
            other_files.append(path.name)

    if other_files:
        raise DataError(
            f"Unexpected non-image files in {folder}: {', '.join(sorted(other_files))}"
        )
    if not images:
        raise DataError(f"No images found in {folder}")
    return sorted(images, key=lambda path: path.name.lower())


def read_rgb_tensor(path: Path, transform: transforms.Compose) -> tuple[torch.Tensor, tuple[int, int]]:
    """Open one RGB image and return a 3x128x128 tensor plus the original (width, height)."""
    try:
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            size = rgb.size
            tensor = transform(rgb)
    except (OSError, UnidentifiedImageError) as exc:
        raise DataError(f"Could not read image: {path}") from exc

    if tensor.ndim != 3 or tuple(tensor.shape) != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise DataError(
            f"Image {path} became tensor shape {tuple(tensor.shape)} "
            f"instead of (3, {IMAGE_SIZE}, {IMAGE_SIZE})."
        )
    return tensor, size


class BottleImageDataset(Dataset):
    """RGB bottle images from an explicit list of file paths."""

    def __init__(self, paths: list[Path], transform: transforms.Compose) -> None:
        if not paths:
            raise DataError("Cannot build a dataset from an empty image list.")
        self.paths = list(paths)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        tensor, _size = read_rgb_tensor(self.paths[index], self.transform)
        return tensor


def _assert_training_paths(paths: list[Path], train_good: Path) -> None:
    allowed = train_good.resolve()
    for path in paths:
        if path.resolve().parent != allowed:
            raise DataError(f"Refusing a training path outside train/good: {path}")
        if "test" in path.parts or "ground_truth" in path.parts:
            raise DataError(f"Refusing to use a test or mask path for training: {path}")


def split_normal_training_images(category_root: Path) -> tuple[list[Path], list[Path]]:
    """Split bottle/train/good into 167 training images and 42 validation images.

    The MVTec test folder is not read here.
    """
    train_good = category_root / "train" / "good"
    paths = list_images(train_good)
    _assert_training_paths(paths, train_good)
    if len(paths) != TRAIN_GOOD_COUNT:
        raise DataError(
            f"Found {len(paths)} images in {train_good}. "
            f"Expected {TRAIN_GOOD_COUNT} normal bottle training images."
        )

    fit_paths, val_paths = train_test_split(
        paths,
        test_size=VAL_RATIO,
        random_state=SEED,
        shuffle=True,
    )
    fit_paths = sorted(fit_paths, key=lambda path: path.name.lower())
    val_paths = sorted(val_paths, key=lambda path: path.name.lower())
    _assert_training_paths(fit_paths + val_paths, train_good)

    if len(fit_paths) != FIT_COUNT or len(val_paths) != VAL_COUNT:
        raise DataError(
            f"The split produced {len(fit_paths)} training images and {len(val_paths)} validation images. "
            f"Expected {FIT_COUNT} and {VAL_COUNT}."
        )
    if set(fit_paths) & set(val_paths):
        raise DataError("The training and validation image lists overlap.")
    if set(fit_paths) | set(val_paths) != set(paths):
        raise DataError("The training and validation lists do not cover every normal training image.")
    return fit_paths, val_paths


@dataclass(frozen=True)
class TestImage:
    path: Path
    label: int
    defect_type: str
    mask_path: Path | None


def expected_mask_path(image_path: Path, category_root: Path) -> Path:
    defect_type = image_path.parent.name
    return category_root / "ground_truth" / defect_type / f"{image_path.stem}_mask.png"


def load_test_images(category_root: Path) -> list[TestImage]:
    """List all 83 bottle test images and require a mask for every defective image."""
    test_root = category_root / "test"
    mask_root = category_root / "ground_truth"
    if not test_root.is_dir():
        raise DataError(f"Bottle test folder not found: {test_root}")
    if not mask_root.is_dir():
        raise DataError(f"Bottle ground-truth folder not found: {mask_root}")

    found_folders = sorted(path.name for path in test_root.iterdir() if path.is_dir())
    expected_folders = sorted(EXPECTED_TEST_COUNTS)
    if found_folders != expected_folders:
        raise DataError(
            f"Bottle test folders are {found_folders}. Expected {expected_folders}."
        )

    items: list[TestImage] = []
    for defect_type, expected_count in sorted(EXPECTED_TEST_COUNTS.items()):
        images = list_images(test_root / defect_type)
        if len(images) != expected_count:
            raise DataError(
                f"{test_root / defect_type} has {len(images)} images. Expected {expected_count}."
            )

        if defect_type == "good":
            for image_path in images:
                items.append(TestImage(image_path, 0, defect_type, None))
            continue

        masks = list_images(mask_root / defect_type)
        if len(masks) != expected_count:
            raise DataError(
                f"{mask_root / defect_type} has {len(masks)} masks. Expected {expected_count}."
            )
        for image_path in images:
            mask_path = expected_mask_path(image_path, category_root)
            if not mask_path.is_file():
                raise DataError(
                    f"Missing ground-truth mask for {image_path}. Expected file: {mask_path}"
                )
            items.append(TestImage(image_path, 1, defect_type, mask_path))

    if len(items) != TEST_TOTAL_COUNT:
        raise DataError(f"Expected {TEST_TOTAL_COUNT} bottle test images, found {len(items)}.")
    defective = sum(item.label for item in items)
    if defective != TEST_TOTAL_COUNT - EXPECTED_TEST_COUNTS["good"]:
        raise DataError(f"Expected 63 defective bottle test images, found {defective}.")
    return items


def select_comparison_images(items: list[TestImage]) -> list[TestImage]:
    """Pick the first two sorted images from each test folder for saved figures."""
    grouped: dict[str, list[TestImage]] = {}
    for item in items:
        grouped.setdefault(item.defect_type, []).append(item)

    selected: list[TestImage] = []
    for defect_type in sorted(EXPECTED_TEST_COUNTS):
        folder_items = grouped.get(defect_type, [])
        if len(folder_items) < COMPARISONS_PER_FOLDER:
            raise DataError(
                f"Need at least {COMPARISONS_PER_FOLDER} images in test/{defect_type} "
                f"to save comparison figures, found {len(folder_items)}."
            )
        ordered = sorted(folder_items, key=lambda item: item.path.name.lower())
        selected.extend(ordered[:COMPARISONS_PER_FOLDER])
    return selected


def load_binary_mask(mask_path: Path, image_size: tuple[int, int]) -> torch.Tensor:
    """Load a ground-truth mask and return a uint8 tensor of shape (height, width)."""
    width, height = image_size
    try:
        with Image.open(mask_path) as mask:
            gray = mask.convert("L")
            mask_size = gray.size
            values = torch.from_numpy(np.array(gray, copy=True))
    except (OSError, UnidentifiedImageError) as exc:
        raise DataError(f"Could not read ground-truth mask: {mask_path}") from exc

    if mask_size != (width, height):
        raise DataError(
            f"Mask size {mask_size[0]}x{mask_size[1]} does not match image size "
            f"{width}x{height}: {mask_path}"
        )
    if values.ndim != 2 or tuple(values.shape) != (height, width):
        raise DataError(f"Mask {mask_path} has an unexpected shape {tuple(values.shape)}.")

    binary = (values > 0).to(torch.uint8)
    if int(binary.sum()) == 0:
        raise DataError(f"Ground-truth mask has no defect pixels: {mask_path}")
    return binary
