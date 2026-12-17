"""Score the saved bottle U-Net on the 13 held-out segmentation images.

Those images are an internal split of the original labeled MVTec bottle test
set. They are not an untouched official MVTec test benchmark. This script
does not train, fine-tune, or choose a threshold. The decision threshold is
the fixed probability 0.5.

Run this only when you intend to evaluate, from the project folder:

    .\\.venv\\Scripts\\python.exe evaluation\\evaluate_unet.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.bottle_data import IMAGE_SIZE, SEED
from ML.segmentation_data import (
    SPLIT_PATH,
    SegmentationDataError,
    SegmentationDataset,
    load_split_entries,
)
from ML.unet import UNet

DEVICE = torch.device("cpu")
PROBABILITY_THRESHOLD = 0.5
TEST_COUNT = 13
TRAIN_COUNT = 37
VAL_COUNT = 13
BASE_CHANNELS = 32
EXPECTED_BEST_EPOCH = 48
EPOCH_LIMIT = 50
LEARNING_RATE = 0.001
BATCH_SIZE = 4

CHECKPOINT_PATH = PROJECT_ROOT / "models" / "bottle_unet.pt"
RESULTS_DIR = PROJECT_ROOT / "results" / "segmentation"
JSON_PATH = RESULTS_DIR / "unet_test_metrics.json"
TEXT_PATH = RESULTS_DIR / "unet_test_metrics.txt"
CSV_PATH = RESULTS_DIR / "unet_per_image_metrics.csv"
COMPARISON_DIR = RESULTS_DIR / "unet_comparisons"

DATA_NOTE = (
    "These are exploratory results on an internal split of the original "
    "labeled MVTec bottle test images. The 13 test images were held out from "
    "U-Net training and from checkpoint selection. They are not the official "
    "MVTec training set, and these numbers are not an untouched official "
    "MVTec benchmark result. Metrics use the 128x128 images and nearest-neighbor "
    "masks seen by the network. The probability threshold is fixed at 0.5 "
    "and was not tuned on test masks."
)
ZERO_DENOMINATOR_RULE = (
    "When a denominator is zero because the ground-truth mask and the "
    "prediction are both empty, precision, recall, F1, Dice, and IoU are 1. "
    "When a denominator is zero because the masks disagree, that score is 0."
)


class EvaluationError(RuntimeError):
    """The checkpoint or the held-out test split cannot be scored."""


@dataclass
class PixelCounts:
    true_positive: int
    false_positive: int
    false_negative: int
    true_negative: int

    def __post_init__(self) -> None:
        values = (
            self.true_positive,
            self.false_positive,
            self.false_negative,
            self.true_negative,
        )
        if any(value < 0 for value in values):
            raise EvaluationError("Pixel counts cannot be negative.")

    @property
    def total(self) -> int:
        return (
            self.true_positive
            + self.false_positive
            + self.false_negative
            + self.true_negative
        )

    def add(self, other: PixelCounts) -> PixelCounts:
        return PixelCounts(
            self.true_positive + other.true_positive,
            self.false_positive + other.false_positive,
            self.false_negative + other.false_negative,
            self.true_negative + other.true_negative,
        )


def require_key(checkpoint: dict, key: str) -> object:
    if key not in checkpoint:
        raise EvaluationError(f"Checkpoint {CHECKPOINT_PATH} is missing '{key}'.")
    return checkpoint[key]


def load_checkpoint() -> dict:
    if not CHECKPOINT_PATH.is_file():
        raise EvaluationError(
            f"Saved U-Net not found at {CHECKPOINT_PATH}. "
            "Train it first with training\\train_unet.py."
        )
    try:
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE, weights_only=False)
    except (OSError, RuntimeError) as exc:
        raise EvaluationError(f"Could not read checkpoint {CHECKPOINT_PATH}: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise EvaluationError(f"Checkpoint {CHECKPOINT_PATH} is not a training record.")
    return checkpoint


def _expect(name: str, actual: object, expected: object) -> None:
    if actual != expected:
        raise EvaluationError(
            f"Checkpoint {name} is {actual!r}. Expected {expected!r}."
        )


def validate_checkpoint(checkpoint: dict) -> float:
    """Check that this file is the bottle U-Net selected at epoch 48."""
    _expect("architecture", require_key(checkpoint, "architecture"), "UNet")
    _expect("category", require_key(checkpoint, "category"), "bottle")
    _expect("base_channels", require_key(checkpoint, "base_channels"), BASE_CHANNELS)
    _expect("image_size", require_key(checkpoint, "image_size"), IMAGE_SIZE)
    _expect("seed", require_key(checkpoint, "seed"), SEED)
    _expect("optimizer", require_key(checkpoint, "optimizer"), "Adam")
    _expect("learning_rate", require_key(checkpoint, "learning_rate"), LEARNING_RATE)
    _expect("batch_size", require_key(checkpoint, "batch_size"), BATCH_SIZE)
    _expect("loss", require_key(checkpoint, "loss"), "BCEWithLogitsLoss + DiceLoss")
    _expect("epoch_limit", require_key(checkpoint, "epoch_limit"), EPOCH_LIMIT)
    _expect("train_count", require_key(checkpoint, "train_count"), TRAIN_COUNT)
    _expect("val_count", require_key(checkpoint, "val_count"), VAL_COUNT)
    _expect("test_count_held_out", require_key(checkpoint, "test_count_held_out"), TEST_COUNT)
    _expect("best_epoch", require_key(checkpoint, "best_epoch"), EXPECTED_BEST_EPOCH)
    _expect(
        "checkpoint_selected_by",
        require_key(checkpoint, "checkpoint_selected_by"),
        "lowest validation loss",
    )
    _expect(
        "official_mvtec_benchmark",
        require_key(checkpoint, "official_mvtec_benchmark"),
        False,
    )
    _expect(
        "test_samples_used_for_training_threshold_or_checkpoint",
        require_key(checkpoint, "test_samples_used_for_training_threshold_or_checkpoint"),
        False,
    )
    _expect(
        "normalization",
        require_key(checkpoint, "normalization"),
        "resize_128_totensor_0_1",
    )
    _expect(
        "mask_encoding",
        require_key(checkpoint, "mask_encoding"),
        "nearest_128_binary_0_1",
    )

    best_val_loss = require_key(checkpoint, "best_val_loss")
    if isinstance(best_val_loss, bool) or not isinstance(best_val_loss, (int, float)):
        raise EvaluationError("Checkpoint validation loss is not a number.")
    best_val_loss = float(best_val_loss)
    if not math.isfinite(best_val_loss):
        raise EvaluationError("Checkpoint validation loss is not finite.")

    state = require_key(checkpoint, "model_state_dict")
    if not isinstance(state, dict) or not state:
        raise EvaluationError("Checkpoint does not contain model weights.")
    expected_keys = set(UNet(base_channels=BASE_CHANNELS).state_dict().keys())
    actual_keys = set(state.keys())
    if actual_keys != expected_keys:
        missing = sorted(expected_keys - actual_keys)
        unexpected = sorted(actual_keys - expected_keys)
        raise EvaluationError(
            "Checkpoint weights do not match UNet with "
            f"{BASE_CHANNELS} base channels. "
            f"Missing: {missing or 'none'}. Unexpected: {unexpected or 'none'}."
        )
    for name, value in state.items():
        if not torch.is_tensor(value) or not bool(torch.isfinite(value).all()):
            raise EvaluationError(f"Checkpoint weight '{name}' is missing or non-finite.")
    return best_val_loss


def load_model(checkpoint: dict) -> UNet:
    model = UNet(base_channels=BASE_CHANNELS).to(DEVICE)
    try:
        model.load_state_dict(checkpoint["model_state_dict"])
    except RuntimeError as exc:
        raise EvaluationError(f"Saved weights do not match UNet: {exc}") from exc
    model.eval()
    with torch.inference_mode():
        probe = model(torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE))
    if tuple(probe.shape) != (1, 1, IMAGE_SIZE, IMAGE_SIZE):
        raise EvaluationError(
            f"U-Net probe output is {tuple(probe.shape)}. "
            f"Expected (1, 1, {IMAGE_SIZE}, {IMAGE_SIZE})."
        )
    if not bool(torch.isfinite(probe).all()):
        raise EvaluationError("U-Net probe produced a non-finite value.")
    return model


def load_test_dataset() -> SegmentationDataset:
    """Build a dataset for the saved test list only."""
    entries = load_split_entries(SPLIT_PATH)
    sizes = {name: len(group) for name, group in entries.items()}
    expected = {"train": TRAIN_COUNT, "validation": VAL_COUNT, "test": TEST_COUNT}
    if sizes != expected:
        raise EvaluationError(f"Split sizes are {sizes}. Expected {expected}.")
    dataset = SegmentationDataset(entries["test"], "test")
    if dataset.split_name != "test" or len(dataset) != TEST_COUNT:
        raise EvaluationError(
            f"Evaluation dataset has {len(dataset)} {dataset.split_name} samples. "
            f"Expected {TEST_COUNT} test samples."
        )
    return dataset


def safe_ratio(numerator: float, denominator: float, both_empty: bool) -> float:
    if denominator == 0:
        return 1.0 if both_empty else 0.0
    value = numerator / denominator
    if not math.isfinite(value):
        raise EvaluationError("A segmentation metric was not finite.")
    return value


def score_counts(counts: PixelCounts) -> dict[str, float]:
    both_empty = (
        counts.true_positive == 0
        and counts.false_positive == 0
        and counts.false_negative == 0
    )
    if counts.total == 0:
        raise EvaluationError("Cannot score an image with no pixels.")
    precision = safe_ratio(
        counts.true_positive,
        counts.true_positive + counts.false_positive,
        both_empty,
    )
    recall = safe_ratio(
        counts.true_positive,
        counts.true_positive + counts.false_negative,
        both_empty,
    )
    dice = safe_ratio(
        2 * counts.true_positive,
        (2 * counts.true_positive) + counts.false_positive + counts.false_negative,
        both_empty,
    )
    iou = safe_ratio(
        counts.true_positive,
        counts.true_positive + counts.false_positive + counts.false_negative,
        both_empty,
    )
    f1 = safe_ratio(2 * precision * recall, precision + recall, both_empty)
    accuracy = safe_ratio(
        counts.true_positive + counts.true_negative,
        counts.total,
        both_empty,
    )
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "dice": dice,
        "iou": iou,
        "pixel_accuracy": accuracy,
    }


def count_pixels(truth: np.ndarray, prediction: np.ndarray) -> PixelCounts:
    if truth.shape != prediction.shape:
        raise EvaluationError(
            f"Ground truth shape {truth.shape} does not match prediction shape {prediction.shape}."
        )
    if truth.dtype != np.bool_ or prediction.dtype != np.bool_:
        raise EvaluationError("Pixel counts require boolean masks.")
    true_positive = int(np.logical_and(prediction, truth).sum())
    false_positive = int(np.logical_and(prediction, np.logical_not(truth)).sum())
    false_negative = int(np.logical_and(np.logical_not(prediction), truth).sum())
    true_negative = int(np.logical_and(np.logical_not(prediction), np.logical_not(truth)).sum())
    counts = PixelCounts(true_positive, false_positive, false_negative, true_negative)
    if counts.total != int(truth.size):
        raise EvaluationError("Pixel counts do not add up to the mask size.")
    return counts


def entry_text(entry: dict, index: int, field: str) -> str:
    value = entry.get(field)
    if not isinstance(value, str) or not value:
        raise EvaluationError(f"Test entry {index} has no {field}.")
    return value


def comparison_file_name(entry: dict, index: int) -> str:
    defect = entry_text(entry, index, "defect_type")
    image_name = Path(entry_text(entry, index, "image_name")).stem
    label = f"{index:02d}_{defect}_{image_name}.png"
    if Path(label).name != label or label.startswith("."):
        raise EvaluationError(f"Refusing comparison file name {label!r}.")
    return label


def predict_sample(
    model: UNet,
    image: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if tuple(image.shape) != (3, IMAGE_SIZE, IMAGE_SIZE):
        raise EvaluationError(f"Test image shape is {tuple(image.shape)}.")
    if tuple(mask.shape) != (1, IMAGE_SIZE, IMAGE_SIZE):
        raise EvaluationError(f"Test mask shape is {tuple(mask.shape)}.")

    batch = image.unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        logits = model(batch)
        probabilities = torch.sigmoid(logits)

    if tuple(probabilities.shape) != (1, 1, IMAGE_SIZE, IMAGE_SIZE):
        raise EvaluationError(f"Probability shape is {tuple(probabilities.shape)}.")
    if not bool(torch.isfinite(probabilities).all()):
        raise EvaluationError("Defect probabilities are not finite.")
    minimum = float(probabilities.min())
    maximum = float(probabilities.max())
    if minimum < 0.0 or maximum > 1.0:
        raise EvaluationError(
            f"Defect probabilities fall outside [0, 1]: min={minimum}, max={maximum}."
        )

    probability_map = probabilities.squeeze(0).squeeze(0).cpu().numpy().astype(np.float64)
    prediction = probability_map >= PROBABILITY_THRESHOLD
    truth = mask.squeeze(0).cpu().numpy() > 0.5
    return truth, prediction, probability_map


def score_test_set(model: UNet, dataset: SegmentationDataset) -> list[dict]:
    rows: list[dict] = []
    for index in range(len(dataset)):
        image, mask = dataset[index]
        truth, prediction, probability_map = predict_sample(model, image, mask)
        counts = count_pixels(truth, prediction)
        metrics = score_counts(counts)
        entry = dataset.entries[index]
        rows.append(
            {
                "sample_index": index + 1,
                "defect_type": entry_text(entry, index, "defect_type"),
                "image_name": entry_text(entry, index, "image_name"),
                "image_relative": entry_text(entry, index, "image_relative"),
                "image_path": str(dataset.paths[index][0]),
                "true_positive": counts.true_positive,
                "false_positive": counts.false_positive,
                "false_negative": counts.false_negative,
                "true_negative": counts.true_negative,
                "truth": truth,
                "prediction": prediction,
                "probability": probability_map,
                **metrics,
            }
        )
    if len(rows) != TEST_COUNT:
        raise EvaluationError(f"Scored {len(rows)} images. Expected {TEST_COUNT}.")
    return rows


def pooled_counts(rows: list[dict]) -> PixelCounts:
    total = PixelCounts(0, 0, 0, 0)
    for row in rows:
        total = total.add(
            PixelCounts(
                row["true_positive"],
                row["false_positive"],
                row["false_negative"],
                row["true_negative"],
            )
        )
    expected_pixels = TEST_COUNT * IMAGE_SIZE * IMAGE_SIZE
    if total.total != expected_pixels:
        raise EvaluationError(
            f"Pooled pixel count is {total.total}. Expected {expected_pixels}."
        )
    return total


def mean_metric(rows: list[dict], name: str) -> float:
    values = [float(row[name]) for row in rows]
    if len(values) != TEST_COUNT or any(not math.isfinite(value) for value in values):
        raise EvaluationError(f"Cannot average per-image {name}.")
    return float(sum(values) / len(values))


def build_report(rows: list[dict], best_val_loss: float) -> dict:
    pooled = score_counts(pooled_counts(rows))
    for name, value in pooled.items():
        if not math.isfinite(value):
            raise EvaluationError(f"Pooled {name} is not finite.")
    mean_dice = mean_metric(rows, "dice")
    mean_iou = mean_metric(rows, "iou")
    per_image = []
    for row in rows:
        per_image.append(
            {
                "sample_index": row["sample_index"],
                "defect_type": row["defect_type"],
                "image_name": row["image_name"],
                "image_relative": row["image_relative"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "dice": row["dice"],
                "iou": row["iou"],
                "pixel_accuracy": row["pixel_accuracy"],
                "true_positive": row["true_positive"],
                "false_positive": row["false_positive"],
                "false_negative": row["false_negative"],
                "true_negative": row["true_negative"],
            }
        )
    return {
        "model": "UNet",
        "category": "bottle",
        "official_mvtec_benchmark": False,
        "data_note": DATA_NOTE,
        "zero_denominator_rule": ZERO_DENOMINATOR_RULE,
        "checkpoint": str(CHECKPOINT_PATH),
        "split_file": str(SPLIT_PATH),
        "device": str(DEVICE),
        "best_epoch": EXPECTED_BEST_EPOCH,
        "checkpoint_selected_by": "lowest validation loss",
        "checkpoint_best_validation_loss": best_val_loss,
        "validation_loss_recomputed": False,
        "trained_or_finetuned_during_evaluation": False,
        "probability_threshold": PROBABILITY_THRESHOLD,
        "threshold_tuned_on_test_masks": False,
        "evaluation_resolution": IMAGE_SIZE,
        "test_images": TEST_COUNT,
        "train_images_not_used": TRAIN_COUNT,
        "validation_images_not_used": VAL_COUNT,
        "pixel_metrics": pooled,
        "mean_per_image_dice": mean_dice,
        "mean_per_image_iou": mean_iou,
        "per_image": per_image,
    }


def write_json(report: dict) -> None:
    JSON_PATH.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


def write_text(report: dict) -> None:
    pixels = report["pixel_metrics"]
    lines = [
        "VisionInspect AI - bottle U-Net segmentation evaluation",
        DATA_NOTE,
        "",
        ZERO_DENOMINATOR_RULE,
        "",
        f"Checkpoint: {report['checkpoint']}",
        f"Split: {report['split_file']}",
        f"Device: {report['device']}",
        f"Best checkpoint epoch: {report['best_epoch']} (selected by validation loss before this run)",
        f"Saved validation loss: {report['checkpoint_best_validation_loss']:.8f}",
        "Validation loss was not recomputed, and it was not used to set the threshold.",
        f"Test images scored: {report['test_images']}",
        f"Probability threshold: {report['probability_threshold']:.1f}",
        "A pixel is predicted defective when its sigmoid probability is greater than or equal to 0.5.",
        "",
        "Pooled pixel metrics",
        f"  Precision:      {pixels['precision']:.6f}",
        f"  Recall:         {pixels['recall']:.6f}",
        f"  F1:             {pixels['f1']:.6f}",
        f"  Dice:           {pixels['dice']:.6f}",
        f"  IoU:            {pixels['iou']:.6f}",
        f"  Pixel accuracy: {pixels['pixel_accuracy']:.6f}",
        "",
        "Mean of the 13 per-image scores",
        f"  Dice: {report['mean_per_image_dice']:.6f}",
        f"  IoU:  {report['mean_per_image_iou']:.6f}",
        "",
        "Per-image Dice and IoU",
    ]
    for row in report["per_image"]:
        lines.append(
            f"  {row['sample_index']:02d}  {row['defect_type']}/{row['image_name']}  "
            f"dice={row['dice']:.6f}  iou={row['iou']:.6f}"
        )
    lines.extend(
        [
            "",
            f"Comparison figures: {COMPARISON_DIR}",
            "Original dataset images and masks were only read.",
            "",
        ]
    )
    TEXT_PATH.write_text("\n".join(lines), encoding="utf-8")


def write_csv(report: dict) -> None:
    fieldnames = [
        "sample_index",
        "defect_type",
        "image_name",
        "image_relative",
        "precision",
        "recall",
        "f1",
        "dice",
        "iou",
        "pixel_accuracy",
        "true_positive",
        "false_positive",
        "false_negative",
        "true_negative",
    ]
    with CSV_PATH.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        for row in report["per_image"]:
            stored = dict(row)
            for name in ("precision", "recall", "f1", "dice", "iou", "pixel_accuracy"):
                stored[name] = f"{row[name]:.8f}"
            writer.writerow(stored)


def save_comparison(row: dict, destination: Path) -> None:
    image_path = Path(row["image_path"])
    if destination.resolve() == image_path.resolve():
        raise EvaluationError(f"Refusing to write a comparison over the source image {image_path}.")
    try:
        destination.resolve().relative_to(COMPARISON_DIR.resolve())
    except ValueError as exc:
        raise EvaluationError(f"Comparison path is outside the results folder: {destination}") from exc

    try:
        with Image.open(image_path) as image:
            original = np.asarray(image.convert("RGB"))
    except (OSError, UnidentifiedImageError) as exc:
        raise EvaluationError(f"Could not read image for the comparison figure: {image_path}") from exc

    figure, axes = plt.subplots(1, 4, figsize=(16, 4))
    axes[0].imshow(original)
    axes[0].set_title("Original image")
    axes[1].imshow(row["truth"], cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("Ground-truth mask")
    axes[2].imshow(row["prediction"], cmap="gray", vmin=0, vmax=1)
    axes[2].set_title("Predicted mask")
    heat = axes[3].imshow(row["probability"], cmap="jet", vmin=0.0, vmax=1.0)
    axes[3].set_title("Probability heatmap")
    figure.colorbar(heat, ax=axes[3], fraction=0.046, pad=0.04)
    for axis in axes:
        axis.axis("off")
    figure.suptitle(
        f"{row['defect_type']}/{row['image_name']}  "
        f"dice={row['dice']:.4f}  iou={row['iou']:.4f}  threshold={PROBABILITY_THRESHOLD:.1f}\n"
        "128x128 evaluation masks. Internal split, not an official MVTec benchmark.",
        fontsize=11,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.86))
    figure.savefig(destination, dpi=100)
    plt.close(figure)


def save_comparisons(rows: list[dict]) -> list[str]:
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for row in rows:
        file_name = comparison_file_name(
            {
                "defect_type": row["defect_type"],
                "image_name": row["image_name"],
            },
            row["sample_index"],
        )
        destination = COMPARISON_DIR / file_name
        save_comparison(row, destination)
        names.append(file_name)
    if len(names) != TEST_COUNT or len(set(names)) != TEST_COUNT:
        raise EvaluationError(f"Saved {len(set(names))} comparison figures. Expected {TEST_COUNT}.")
    return names


def evaluate() -> None:
    print("VisionInspect AI - bottle U-Net evaluation", flush=True)
    print(DATA_NOTE, flush=True)
    print(f"Device: {DEVICE}", flush=True)
    if torch.cuda.is_available():
        print("CUDA is available on this machine. This evaluation still uses the CPU.", flush=True)

    checkpoint = load_checkpoint()
    best_val_loss = validate_checkpoint(checkpoint)
    model = load_model(checkpoint)
    dataset = load_test_dataset()
    print(f"Loaded U-Net checkpoint from epoch {EXPECTED_BEST_EPOCH}.", flush=True)
    print(f"Scoring {TEST_COUNT} held-out test images at probability threshold {PROBABILITY_THRESHOLD:.1f}.", flush=True)

    rows = score_test_set(model, dataset)
    report = build_report(rows, best_val_loss)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    write_json(report)
    write_text(report)
    write_csv(report)
    comparison_names = save_comparisons(rows)

    pixels = report["pixel_metrics"]
    print(
        "Pooled pixels  "
        f"precision={pixels['precision']:.6f}  "
        f"recall={pixels['recall']:.6f}  "
        f"f1={pixels['f1']:.6f}  "
        f"dice={pixels['dice']:.6f}  "
        f"iou={pixels['iou']:.6f}  "
        f"accuracy={pixels['pixel_accuracy']:.6f}",
        flush=True,
    )
    print(
        "Mean per image  "
        f"dice={report['mean_per_image_dice']:.6f}  "
        f"iou={report['mean_per_image_iou']:.6f}",
        flush=True,
    )
    print(f"Saved metrics JSON: {JSON_PATH}", flush=True)
    print(f"Saved metrics text: {TEXT_PATH}", flush=True)
    print(f"Saved per-image CSV: {CSV_PATH}", flush=True)
    print(f"Saved {len(comparison_names)} comparison figures: {COMPARISON_DIR}", flush=True)


def main() -> None:
    try:
        evaluate()
    except (EvaluationError, SegmentationDataError) as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
