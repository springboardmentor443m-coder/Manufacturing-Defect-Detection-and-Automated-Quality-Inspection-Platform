"""Train the bottle autoencoder on normal images and save both thresholds.

Run this with the project virtual environment:

    .\\.venv\\Scripts\\python.exe training\\train_bottle.py

The MVTec bottle test folder is not opened by this script.
"""

from __future__ import annotations

import csv
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ML.autoencoder import ConvAutoencoder
from ML.bottle_data import (
    FIT_COUNT,
    IMAGE_SIZE,
    SEED,
    THRESHOLD_PERCENTILE,
    VAL_COUNT,
    VAL_RATIO,
    BottleImageDataset,
    DataError,
    bottle_root,
    build_transform,
    model_checkpoint_path,
    project_root,
    read_dataset_root,
    split_normal_training_images,
    training_log_path,
)

EPOCHS = 40
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
DEVICE = torch.device("cpu")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(paths: list[Path], transform, shuffle: bool) -> DataLoader:
    dataset = BottleImageDataset(paths, transform)
    generator = torch.Generator()
    generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        generator=generator if shuffle else None,
    )


def average_reconstruction_loss(model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer | None) -> float:
    """Mean squared error, averaged once per image."""
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    image_count = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images in loader:
            images = images.to(DEVICE)
            if training:
                optimizer.zero_grad(set_to_none=True)
            reconstruction = model(images)
            if reconstruction.shape != images.shape:
                raise DataError(
                    f"Reconstruction shape {tuple(reconstruction.shape)} "
                    f"does not match input shape {tuple(images.shape)}."
                )
            loss = nn.functional.mse_loss(reconstruction, images)
            if training:
                loss.backward()
                optimizer.step()
            batch_count = int(images.shape[0])
            total_loss += float(loss.detach()) * batch_count
            image_count += batch_count

    if image_count == 0:
        raise DataError("Cannot compute loss because the loader has no images.")
    return total_loss / image_count


def check_output_shape(model: nn.Module) -> None:
    model.eval()
    with torch.inference_mode():
        sample = torch.zeros(1, 3, IMAGE_SIZE, IMAGE_SIZE, device=DEVICE)
        output = model(sample)
    expected = (1, 3, IMAGE_SIZE, IMAGE_SIZE)
    if tuple(output.shape) != expected:
        raise DataError(
            f"Autoencoder output shape is {tuple(output.shape)}. Expected {expected}."
        )
    print(f"Autoencoder shape check passed: output is {tuple(output.shape)}", flush=True)


def calibrate_thresholds(model: nn.Module, loader: DataLoader) -> tuple[float, float, np.ndarray]:
    """Set image and pixel thresholds from normal validation reconstruction errors."""
    model.eval()
    image_scores: list[np.ndarray] = []
    pixel_errors: list[np.ndarray] = []
    seen = 0
    with torch.inference_mode():
        for images in loader:
            images = images.to(DEVICE)
            reconstruction = model(images)
            squared_error = (reconstruction - images) ** 2
            image_scores.append(squared_error.mean(dim=(1, 2, 3)).cpu().numpy())
            pixel_errors.append(squared_error.mean(dim=1).cpu().numpy())
            seen += int(images.shape[0])

    if seen != VAL_COUNT:
        raise DataError(
            f"Threshold calibration saw {seen} images. Expected {VAL_COUNT} normal validation images."
        )

    scores = np.concatenate(image_scores).astype(np.float64)
    pixels = np.concatenate(pixel_errors).reshape(-1).astype(np.float64)
    if scores.shape != (VAL_COUNT,):
        raise DataError(f"Expected {VAL_COUNT} validation image scores, got {scores.shape}.")

    image_threshold = float(np.percentile(scores, THRESHOLD_PERCENTILE))
    pixel_threshold = float(np.percentile(pixels, THRESHOLD_PERCENTILE))
    if not math.isfinite(image_threshold) or not math.isfinite(pixel_threshold):
        raise DataError("Threshold calibration produced a value that is not a finite number.")
    return image_threshold, pixel_threshold, scores


def train() -> None:
    set_seed(SEED)
    root = project_root()
    dataset_root = read_dataset_root(root)
    category_root = bottle_root(dataset_root)
    fit_paths, val_paths = split_normal_training_images(category_root)

    print("VisionInspect AI - bottle autoencoder training", flush=True)
    print(f"Python device: {DEVICE}", flush=True)
    if torch.cuda.is_available():
        print("CUDA is available on this machine. This training run still uses the CPU.", flush=True)
    print(f"Dataset: {dataset_root}", flush=True)
    print(f"Training images: {len(fit_paths)} from {category_root / 'train' / 'good'}", flush=True)
    print(f"Validation images: {len(val_paths)} from the same normal training folder", flush=True)
    print("The bottle test folder is not used for training or thresholds.", flush=True)

    if len(fit_paths) != FIT_COUNT or len(val_paths) != VAL_COUNT:
        raise DataError(
            f"Refusing to train on {len(fit_paths)} images with {len(val_paths)} validation images."
        )

    transform = build_transform()
    train_loader = make_loader(fit_paths, transform, shuffle=True)
    val_loader = make_loader(val_paths, transform, shuffle=False)

    model = ConvAutoencoder().to(DEVICE)
    check_output_shape(model)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    log_path = training_log_path(root)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch: int | None = None

    with log_path.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "is_best"])

        for epoch in range(1, EPOCHS + 1):
            train_loss = average_reconstruction_loss(model, train_loader, optimizer)
            val_loss = average_reconstruction_loss(model, val_loader, None)
            if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                raise DataError(
                    f"Loss became non-finite at epoch {epoch} "
                    f"(train={train_loss}, validation={val_loss}). No model was saved."
                )

            is_best = val_loss < best_loss
            if is_best:
                best_loss = val_loss
                best_epoch = epoch
                best_state = {
                    name: value.detach().cpu().clone()
                    for name, value in model.state_dict().items()
                }

            writer.writerow([epoch, f"{train_loss:.8f}", f"{val_loss:.8f}", int(is_best)])
            log_file.flush()
            marker = "  best validation loss" if is_best else ""
            print(
                f"Epoch {epoch:02d}/{EPOCHS}  train_loss={train_loss:.6f}  "
                f"val_loss={val_loss:.6f}{marker}",
                flush=True,
            )

    if best_state is None or best_epoch is None:
        raise DataError("Training ended without a saved validation checkpoint.")

    model.load_state_dict(best_state)
    print(
        f"Restored the best validation epoch: {best_epoch} with val_loss={best_loss:.6f}",
        flush=True,
    )
    print("Calibrating thresholds on the 42 normal validation images.", flush=True)
    image_threshold, pixel_threshold, val_scores = calibrate_thresholds(model, val_loader)
    print(f"Image threshold, {THRESHOLD_PERCENTILE}th percentile: {image_threshold:.8f}", flush=True)
    print(f"Pixel threshold, {THRESHOLD_PERCENTILE}th percentile: {pixel_threshold:.8f}", flush=True)

    checkpoint_path = model_checkpoint_path(root)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state,
        "architecture": "ConvAutoencoder",
        "category": "bottle",
        "image_size": IMAGE_SIZE,
        "normalization": "resize_128_totensor_0_1",
        "seed": SEED,
        "val_ratio": VAL_RATIO,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "train_count": len(fit_paths),
        "val_count": len(val_paths),
        "fit_images": [path.name for path in fit_paths],
        "val_images": [path.name for path in val_paths],
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "threshold_rule": "predict defective when score is greater than the validation percentile",
        "test_images_used_for_training_or_threshold": False,
        "val_image_score_min": float(val_scores.min()),
        "val_image_score_max": float(val_scores.max()),
        "val_image_score_mean": float(val_scores.mean()),
    }
    torch.save(checkpoint, checkpoint_path)

    print(f"Saved training log: {log_path}", flush=True)
    print(f"Saved model and thresholds: {checkpoint_path}", flush=True)
    print(
        "Next command: .\\.venv\\Scripts\\python.exe evaluation\\evaluate_bottle.py",
        flush=True,
    )


def main() -> None:
    try:
        train()
    except DataError as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
