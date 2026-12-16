"""Score the saved bottle model on the 83 test images.

Run this only after training has saved models\\bottle_autoencoder.pt:

    .\\.venv\\Scripts\\python.exe evaluation\\evaluate_bottle.py

Thresholds are read from the checkpoint. This script does not change them.
"""

from __future__ import annotations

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
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.autoencoder import ConvAutoencoder
from ML.bottle_data import (
    COMPARISONS_PER_FOLDER,
    IMAGE_SIZE,
    TEST_TOTAL_COUNT,
    THRESHOLD_PERCENTILE,
    DataError,
    TestImage,
    bottle_root,
    build_transform,
    comparisons_dir,
    load_binary_mask,
    load_test_images,
    metrics_json_path,
    metrics_text_path,
    model_checkpoint_path,
    project_root,
    read_dataset_root,
    read_rgb_tensor,
    select_comparison_images,
)

DEVICE = torch.device("cpu")


@dataclass
class ScoredImage:
    item: TestImage
    image_score: float
    size: tuple[int, int]
    heatmap: np.ndarray
    mask: np.ndarray


def require_key(checkpoint: dict, key: str, checkpoint_path: Path):
    if key not in checkpoint:
        raise DataError(f"Checkpoint {checkpoint_path} is missing '{key}'. Train the model again.")
    return checkpoint[key]


def load_checkpoint(checkpoint_path: Path) -> dict:
    if not checkpoint_path.is_file():
        raise DataError(
            "Saved bottle model not found at "
            f"{checkpoint_path}. Run training first: "
            ".\\.venv\\Scripts\\python.exe training\\train_bottle.py"
        )
    try:
        checkpoint = torch.load(checkpoint_path, map_location=DEVICE, weights_only=False)
    except (OSError, RuntimeError) as exc:
        raise DataError(f"Could not read checkpoint {checkpoint_path}: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise DataError(f"Checkpoint {checkpoint_path} does not contain the expected training record.")
    return checkpoint


def validate_checkpoint(checkpoint: dict, checkpoint_path: Path) -> tuple[float, float]:
    architecture = require_key(checkpoint, "architecture", checkpoint_path)
    category = require_key(checkpoint, "category", checkpoint_path)
    image_size = require_key(checkpoint, "image_size", checkpoint_path)
    train_count = require_key(checkpoint, "train_count", checkpoint_path)
    val_count = require_key(checkpoint, "val_count", checkpoint_path)
    fit_images = require_key(checkpoint, "fit_images", checkpoint_path)
    val_images = require_key(checkpoint, "val_images", checkpoint_path)
    used_test = require_key(checkpoint, "test_images_used_for_training_or_threshold", checkpoint_path)
    image_threshold = float(require_key(checkpoint, "image_threshold", checkpoint_path))
    pixel_threshold = float(require_key(checkpoint, "pixel_threshold", checkpoint_path))
    percentile = require_key(checkpoint, "threshold_percentile", checkpoint_path)

    if architecture != "ConvAutoencoder" or category != "bottle":
        raise DataError(
            f"Checkpoint {checkpoint_path} is for {category} / {architecture}, not the bottle autoencoder."
        )
    if int(image_size) != IMAGE_SIZE:
        raise DataError(f"Checkpoint image size is {image_size}. This evaluation expects {IMAGE_SIZE}.")
    if int(train_count) != 167 or int(val_count) != 42:
        raise DataError(
            f"Checkpoint used {train_count} training images and {val_count} validation images. "
            "Expected 167 and 42."
        )
    if len(fit_images) != 167 or len(val_images) != 42:
        raise DataError("Checkpoint image-name lists do not have 167 training and 42 validation names.")
    if set(fit_images) & set(val_images):
        raise DataError("Checkpoint training and validation names overlap.")
    if used_test:
        raise DataError("Checkpoint says test images were used while setting the model or threshold.")
    if int(percentile) != THRESHOLD_PERCENTILE:
        raise DataError(
            f"Checkpoint percentile is {percentile}. Expected {THRESHOLD_PERCENTILE}."
        )
    best_epoch = require_key(checkpoint, "best_epoch", checkpoint_path)
    best_val_loss = float(require_key(checkpoint, "best_val_loss", checkpoint_path))
    if not isinstance(best_epoch, int) or best_epoch < 1:
        raise DataError(f"Checkpoint best epoch is not a completed epoch: {best_epoch}")
    if not math.isfinite(best_val_loss):
        raise DataError("Checkpoint validation loss is not a finite number.")
    if not math.isfinite(image_threshold) or not math.isfinite(pixel_threshold):
        raise DataError("Checkpoint thresholds are not finite numbers.")
    return image_threshold, pixel_threshold


def load_model(checkpoint: dict) -> ConvAutoencoder:
    model = ConvAutoencoder().to(DEVICE)
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise DataError("Checkpoint does not contain model weights.")
    try:
        model.load_state_dict(state)
    except RuntimeError as exc:
        raise DataError(f"Saved weights do not match ConvAutoencoder: {exc}") from exc
    model.eval()
    return model


def score_image(model: ConvAutoencoder, item: TestImage, transform) -> ScoredImage:
    tensor, size = read_rgb_tensor(item.path, transform)
    width, height = size
    batch = tensor.unsqueeze(0).to(DEVICE)
    with torch.inference_mode():
        reconstruction = model(batch)
        if tuple(reconstruction.shape) != tuple(batch.shape):
            raise DataError(
                f"Reconstruction shape {tuple(reconstruction.shape)} does not match {tuple(batch.shape)} "
                f"for {item.path}."
            )
        squared_error = (reconstruction - batch) ** 2
        pixel_errors = squared_error.mean(dim=1).flatten()
        top_k = max(1, int(np.ceil(pixel_errors.numel() * 0.01)))
        image_score = float(torch.topk(pixel_errors, k=top_k).values.mean())
        
        pixel_error = squared_error.mean(dim=1, keepdim=True)
        heatmap_tensor = F.interpolate(
            pixel_error,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
    heatmap = heatmap_tensor.squeeze(0).squeeze(0).cpu().numpy().astype(np.float32)
    if heatmap.shape != (height, width):
        raise DataError(
            f"Heatmap shape {heatmap.shape} does not match image {(height, width)} for {item.path}."
        )

    if item.label == 0:
        if item.mask_path is not None:
            raise DataError(f"Normal test image unexpectedly has a mask path: {item.path}")
        mask = np.zeros((height, width), dtype=np.uint8)
    else:
        if item.mask_path is None:
            raise DataError(f"Defective test image has no mask path: {item.path}")
        mask = load_binary_mask(item.mask_path, size).numpy()

    if not math.isfinite(image_score) or not np.isfinite(heatmap).all():
        raise DataError(f"Scoring produced a non-finite value for {item.path}.")
    return ScoredImage(item, image_score, size, heatmap, mask)


def metric_block(labels: np.ndarray, scores: np.ndarray, predictions: np.ndarray) -> dict[str, float | int]:
    labels = np.asarray(labels).ravel()
    scores = np.asarray(scores).ravel()
    predictions = np.asarray(predictions).ravel()
    if labels.size == 0:
        raise DataError("Cannot calculate metrics because there are no values.")
    if labels.shape != scores.shape or labels.shape != predictions.shape:
        raise DataError(
            "Metric inputs have different shapes: "
            f"labels {labels.shape}, scores {scores.shape}, predictions {predictions.shape}."
        )
    unique_labels = np.unique(labels)
    if unique_labels.size < 2:
        raise DataError(
            "Cannot calculate AUROC because the labels contain only one class: "
            f"{unique_labels.tolist()}."
        )

    precision = float(precision_score(labels, predictions, pos_label=1, zero_division=0))
    recall = float(recall_score(labels, predictions, pos_label=1, zero_division=0))
    f1 = float(f1_score(labels, predictions, pos_label=1, zero_division=0))
    auroc = float(roc_auc_score(labels, scores))
    true_negative, false_positive, false_negative, true_positive = confusion_matrix(
        labels, predictions, labels=[0, 1]
    ).ravel()
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auroc": auroc,
        "true_positive": int(true_positive),
        "false_positive": int(false_positive),
        "true_negative": int(true_negative),
        "false_negative": int(false_negative),
        "positive_count": int(np.sum(labels == 1)),
        "total_count": int(labels.size),
    }


def save_comparison(
    model: ConvAutoencoder,
    scored: ScoredImage,
    image_threshold: float,
    pixel_threshold: float,
    destination: Path,
    transform,
) -> None:
    tensor, size = read_rgb_tensor(scored.item.path, transform)
    width, height = size
    with torch.inference_mode():
        reconstruction = model(tensor.unsqueeze(0).to(DEVICE))
        resized = F.interpolate(
            reconstruction,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )
    rebuilt = resized.squeeze(0).permute(1, 2, 0).cpu().numpy()
    rebuilt = np.clip(rebuilt, 0.0, 1.0)

    try:
        with Image.open(scored.item.path) as image:
            original = np.asarray(image.convert("RGB"))
    except OSError as exc:
        raise DataError(f"Could not read image for comparison figure: {scored.item.path}") from exc

    prediction = "defective" if scored.image_score > image_threshold else "normal"
    truth = "defective" if scored.item.label == 1 else "normal"
    color_max = max(float(np.max(scored.heatmap)), float(pixel_threshold))

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[1].imshow(rebuilt)
    axes[1].set_title("Reconstruction")
    heat = axes[2].imshow(scored.heatmap, cmap="jet", vmin=0.0, vmax=color_max)
    axes[2].set_title("Anomaly heatmap")
    figure.colorbar(heat, ax=axes[2], fraction=0.046, pad=0.04)
    for axis in axes:
        axis.axis("off")
    figure.suptitle(
        f"{scored.item.defect_type}/{scored.item.path.name}  true={truth}  "
        f"score={scored.image_score:.6f}  threshold={image_threshold:.6f}  prediction={prediction}"
    )
    figure.tight_layout(rect=(0, 0, 1, 0.90))
    figure.savefig(destination, dpi=100)
    plt.close(figure)


def write_text_report(path: Path, report: dict) -> None:
    image_metrics = report["image_level"]
    all_pixels = report["pixel_level_all_test_images"]
    defect_pixels = report["pixel_level_defective_images_only"]
    lines = [
        "VisionInspect AI - bottle anomaly evaluation",
        f"Dataset: {report['dataset_root']}",
        f"Checkpoint: {report['checkpoint']}",
        "Thresholds were loaded from the checkpoint and were not changed during evaluation.",
        "",
        f"Test images: {report['test_images']}",
        f"Normal test images: {report['test_normal']}",
        f"Defective test images: {report['test_defective']}",
        f"Best training epoch: {report['best_epoch']}",
        f"Best validation loss: {report['best_val_loss']:.8f}",
        f"Image threshold ({report['threshold_percentile']}th percentile of normal validation scores): "
        f"{report['image_threshold']:.8f}",
        f"Pixel threshold ({report['threshold_percentile']}th percentile of normal validation pixel errors): "
        f"{report['pixel_threshold']:.8f}",
        "An image or pixel is predicted defective when its score is greater than the saved threshold.",
        "",
        "Image-level metrics",
        f"  Precision: {image_metrics['precision']:.6f}",
        f"  Recall:    {image_metrics['recall']:.6f}",
        f"  F1:        {image_metrics['f1']:.6f}",
        f"  AUROC:     {image_metrics['auroc']:.6f}",
        f"  True positive:  {image_metrics['true_positive']}",
        f"  False positive: {image_metrics['false_positive']}",
        f"  True negative:  {image_metrics['true_negative']}",
        f"  False negative: {image_metrics['false_negative']}",
        "",
        "Pixel-level metrics on all test images",
        f"  Precision: {all_pixels['precision']:.6f}",
        f"  Recall:    {all_pixels['recall']:.6f}",
        f"  F1:        {all_pixels['f1']:.6f}",
        f"  AUROC:     {all_pixels['auroc']:.6f}",
        f"  Defect pixels: {all_pixels['positive_count']}",
        f"  Total pixels:  {all_pixels['total_count']}",
        "",
        "Pixel-level metrics on defective test images only",
        f"  Precision: {defect_pixels['precision']:.6f}",
        f"  Recall:    {defect_pixels['recall']:.6f}",
        f"  F1:        {defect_pixels['f1']:.6f}",
        f"  AUROC:     {defect_pixels['auroc']:.6f}",
        f"  Defect pixels: {defect_pixels['positive_count']}",
        f"  Total pixels:  {defect_pixels['total_count']}",
        "",
        "Comparison figures",
        "Metrics use every bottle test image.",
        f"Figures use the first {COMPARISONS_PER_FOLDER} sorted images from each test folder.",
        *[f"  {name}" for name in report["comparison_images"]],
        "",
        "Notes",
        *[f"  - {note}" for note in report["notes"]],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def evaluate() -> None:
    root = project_root()
    dataset_root = read_dataset_root(root)
    category_root = bottle_root(dataset_root)
    checkpoint_path = model_checkpoint_path(root)
    checkpoint = load_checkpoint(checkpoint_path)
    image_threshold, pixel_threshold = validate_checkpoint(checkpoint, checkpoint_path)
    model = load_model(checkpoint)
    transform = build_transform()

    items = load_test_images(category_root)
    samples = select_comparison_images(items)
    sample_paths = {item.path for item in samples}
    normal_count = sum(item.label == 0 for item in items)
    defective_count = sum(item.label == 1 for item in items)

    print("VisionInspect AI - bottle anomaly evaluation", flush=True)
    print(f"Dataset: {dataset_root}", flush=True)
    print(f"Checkpoint: {checkpoint_path}", flush=True)
    print(f"Test images: {len(items)} ({normal_count} normal, {defective_count} defective)", flush=True)
    print(f"Image threshold: {image_threshold:.8f}", flush=True)
    print(f"Pixel threshold: {pixel_threshold:.8f}", flush=True)
    print("Thresholds are used as saved. They are not recalculated from test images.", flush=True)

    if len(items) != TEST_TOTAL_COUNT:
        raise DataError(f"Expected {TEST_TOTAL_COUNT} test images, found {len(items)}.")

    scored_items: list[ScoredImage] = []
    for index, item in enumerate(items, start=1):
        print(f"Scoring test image {index}/{len(items)}: {item.path}", flush=True)
        scored_items.append(score_image(model, item, transform))

    labels = np.asarray([scored.item.label for scored in scored_items], dtype=np.int64)
    scores = np.asarray([scored.image_score for scored in scored_items], dtype=np.float64)
    predictions = (scores > image_threshold).astype(np.int64)
    print("Calculating image-level precision, recall, F1, and AUROC.", flush=True)
    image_metrics = metric_block(labels, scores, predictions)

    print("Calculating pixel-level metrics. This can take a minute.", flush=True)
    pixel_labels = np.concatenate([scored.mask.ravel() for scored in scored_items])
    pixel_scores = np.concatenate([scored.heatmap.ravel() for scored in scored_items])
    pixel_predictions = (pixel_scores > pixel_threshold).astype(np.uint8)
    all_pixel_metrics = metric_block(pixel_labels, pixel_scores, pixel_predictions)

    defective_positions = [index for index, scored in enumerate(scored_items) if scored.item.label == 1]
    if len(defective_positions) != 63:
        raise DataError(f"Expected 63 defective test images, found {len(defective_positions)}.")
    defective_labels = np.concatenate([scored_items[index].mask.ravel() for index in defective_positions])
    defective_scores = np.concatenate([scored_items[index].heatmap.ravel() for index in defective_positions])
    defective_predictions = (defective_scores > pixel_threshold).astype(np.uint8)
    defective_pixel_metrics = metric_block(defective_labels, defective_scores, defective_predictions)

    figure_dir = comparisons_dir(root)
    figure_dir.mkdir(parents=True, exist_ok=True)
    comparison_names: list[str] = []
    saved_figures = 0
    for scored in scored_items:
        if scored.item.path not in sample_paths:
            continue
        file_name = f"{scored.item.defect_type}_{scored.item.path.stem}.png"
        destination = figure_dir / file_name
        print(f"Saving comparison figure: {destination}", flush=True)
        save_comparison(model, scored, image_threshold, pixel_threshold, destination, transform)
        if not destination.is_file():
            raise DataError(f"Comparison figure was not created: {destination}")
        comparison_names.append(file_name)
        saved_figures += 1

    expected_figures = COMPARISONS_PER_FOLDER * 4
    if saved_figures != expected_figures:
        raise DataError(f"Saved {saved_figures} comparison figures. Expected {expected_figures}.")

    report = {
        "category": "bottle",
        "dataset_root": str(dataset_root),
        "checkpoint": str(checkpoint_path),
        "image_size": IMAGE_SIZE,
        "test_images": len(items),
        "test_normal": normal_count,
        "test_defective": defective_count,
        "best_epoch": int(checkpoint["best_epoch"]),
        "best_val_loss": float(checkpoint["best_val_loss"]),
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "image_level": image_metrics,
        "pixel_level_all_test_images": all_pixel_metrics,
        "pixel_level_defective_images_only": defective_pixel_metrics,
        "comparison_images": comparison_names,
        "notes": [
            "Training and threshold calibration used normal bottle training images only.",
            "An image or pixel is predicted defective when its score is greater than the saved threshold.",
            "Pixel scores are the channel average of squared reconstruction error, enlarged from 128x128 to the original image size with bilinear interpolation.",
            "Normal test images are scored against a blank mask because the dataset has no ground-truth mask for good images.",
            "Comparison figures show the first 2 sorted images from each bottle test folder. Metrics use all 83 test images.",
        ],
    }

    json_path = metrics_json_path(root)
    text_path = metrics_text_path(root)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    write_text_report(text_path, report)

    print("Image-level results", flush=True)
    print(f"  Precision: {image_metrics['precision']:.6f}", flush=True)
    print(f"  Recall:    {image_metrics['recall']:.6f}", flush=True)
    print(f"  F1:        {image_metrics['f1']:.6f}", flush=True)
    print(f"  AUROC:     {image_metrics['auroc']:.6f}", flush=True)
    print("Pixel-level results on all test images", flush=True)
    print(f"  Precision: {all_pixel_metrics['precision']:.6f}", flush=True)
    print(f"  Recall:    {all_pixel_metrics['recall']:.6f}", flush=True)
    print(f"  F1:        {all_pixel_metrics['f1']:.6f}", flush=True)
    print(f"  AUROC:     {all_pixel_metrics['auroc']:.6f}", flush=True)
    print("Pixel-level results on defective images only", flush=True)
    print(f"  Precision: {defective_pixel_metrics['precision']:.6f}", flush=True)
    print(f"  Recall:    {defective_pixel_metrics['recall']:.6f}", flush=True)
    print(f"  F1:        {defective_pixel_metrics['f1']:.6f}", flush=True)
    print(f"  AUROC:     {defective_pixel_metrics['auroc']:.6f}", flush=True)
    print(f"Saved metrics: {text_path}", flush=True)
    print(f"Saved metrics: {json_path}", flush=True)
    print(f"Saved comparison figures: {figure_dir}", flush=True)


def main() -> None:
    try:
        evaluate()
    except DataError as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
