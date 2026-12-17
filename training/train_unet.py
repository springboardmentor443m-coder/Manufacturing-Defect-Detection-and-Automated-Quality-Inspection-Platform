"""Train the bottle U-Net on the exploratory segmentation split.

The 37 training images come from an internal split of the original labeled
MVTec bottle test images. They are not the official MVTec training set.
The 13 validation images are used only to measure loss and to choose the
checkpoint. The 13 test images are never loaded for training, threshold
selection, or checkpoint selection. A result from this script is not an
untouched official MVTec benchmark result.

Run this only after you intend to train, using the project virtual environment:

    .\\.venv\\Scripts\\python.exe training\\train_unet.py
"""

from __future__ import annotations

import csv
import json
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

from ML.bottle_data import IMAGE_SIZE, SEED
from ML.segmentation_data import (
    SPLIT_PATH,
    SegmentationDataError,
    SegmentationDataset,
    load_split_entries,
)
from ML.unet import UNet

EPOCHS = 50
BATCH_SIZE = 4
LEARNING_RATE = 0.001
TRAIN_COUNT = 37
VAL_COUNT = 13
TEST_COUNT = 13
BASE_CHANNELS = 32
DICE_SMOOTH = 1.0
DEVICE = torch.device("cpu")

MODEL_PATH = PROJECT_ROOT / "models" / "bottle_unet.pt"
RESULTS_DIR = PROJECT_ROOT / "results" / "segmentation"
LOG_PATH = RESULTS_DIR / "unet_training_log.csv"
CONFIG_PATH = RESULTS_DIR / "unet_training_config.json"

LOSS_NAME = "BCEWithLogitsLoss + DiceLoss"
DATA_NOTE = (
    "The 37 training images come from an internal split of the original "
    "labeled MVTec bottle test images, not the official MVTec training set. "
    "Validation loss uses the 13 images in the internal validation split. "
    "The 13 internal test images are not used for training, threshold "
    "selection, or checkpoint selection. Do not describe this run as an "
    "untouched official MVTec benchmark result."
)


class TrainingError(RuntimeError):
    """Training stopped because a loss or the model weights cannot be trusted."""


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def combined_bce_dice_loss(
    logits: torch.Tensor,
    masks: torch.Tensor,
    bce_loss: nn.BCEWithLogitsLoss,
) -> torch.Tensor:
    """Add pixel BCE to a per-image soft Dice loss.

    Dice is there because defect pixels cover only a small part of each mask.
    BCEWithLogitsLoss consumes logits directly. Dice applies sigmoid itself.
    """
    bce = bce_loss(logits, masks)
    probabilities = torch.sigmoid(logits)
    spatial_dims = (1, 2, 3)
    intersection = (probabilities * masks).sum(dim=spatial_dims)
    denominator = probabilities.sum(dim=spatial_dims) + masks.sum(dim=spatial_dims)
    dice = (2.0 * intersection + DICE_SMOOTH) / (denominator + DICE_SMOOTH)
    return bce + (1.0 - dice.mean())


def require_finite(name: str, value: float, epoch: int) -> None:
    if not math.isfinite(value):
        raise TrainingError(
            f"{name} became non-finite at epoch {epoch} (value={value}). "
            f"Training stopped. {MODEL_PATH.name} was not written."
        )


def require_finite_tensor(name: str, value: torch.Tensor, epoch: int, batch_index: int) -> None:
    if not bool(torch.isfinite(value).all()):
        raise TrainingError(
            f"{name} became non-finite at epoch {epoch}, batch {batch_index}. "
            f"Training stopped before the optimizer step. {MODEL_PATH.name} was not written."
        )


def weights_are_finite(model: nn.Module) -> bool:
    return all(bool(torch.isfinite(parameter).all()) for parameter in model.parameters())


def make_loader(dataset: SegmentationDataset, shuffle: bool) -> DataLoader:
    generator = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(SEED)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=False,
        generator=generator,
    )


def load_train_and_validation() -> tuple[DataLoader, DataLoader]:
    """Build loaders for train and validation. The test list is never loaded."""
    entries = load_split_entries(SPLIT_PATH)
    split_sizes = {name: len(group) for name, group in entries.items()}
    expected = {"train": TRAIN_COUNT, "validation": VAL_COUNT, "test": TEST_COUNT}
    if split_sizes != expected:
        raise TrainingError(
            f"Refusing to train. Split sizes are {split_sizes}. Expected {expected}."
        )

    # The test entries stay in the split file and are not turned into a dataset.
    train_dataset = SegmentationDataset(entries["train"], "train")
    val_dataset = SegmentationDataset(entries["validation"], "validation")
    if len(train_dataset) != TRAIN_COUNT or len(val_dataset) != VAL_COUNT:
        raise TrainingError(
            f"Refusing to train on {len(train_dataset)} images "
            f"with {len(val_dataset)} validation images."
        )
    return make_loader(train_dataset, shuffle=True), make_loader(val_dataset, shuffle=False)


def run_epoch(
    model: UNet,
    loader: DataLoader,
    criterion: nn.BCEWithLogitsLoss,
    optimizer: torch.optim.Optimizer | None,
    epoch: int,
    expected_count: int,
) -> float:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    image_count = 0

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for batch_index, (images, masks) in enumerate(loader, start=1):
            images = images.to(DEVICE)
            masks = masks.to(DEVICE)
            if tuple(images.shape)[1:] != (3, IMAGE_SIZE, IMAGE_SIZE):
                raise TrainingError(
                    f"Epoch {epoch} batch {batch_index} images have shape {tuple(images.shape)}."
                )
            if tuple(masks.shape)[1:] != (1, IMAGE_SIZE, IMAGE_SIZE):
                raise TrainingError(
                    f"Epoch {epoch} batch {batch_index} masks have shape {tuple(masks.shape)}."
                )

            if training:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            if tuple(logits.shape) != tuple(masks.shape):
                raise TrainingError(
                    f"Logits shape {tuple(logits.shape)} does not match "
                    f"mask shape {tuple(masks.shape)}."
                )

            loss = combined_bce_dice_loss(logits, masks, criterion)
            require_finite_tensor("Loss", loss, epoch, batch_index)

            if training:
                loss.backward()
                optimizer.step()
                if not weights_are_finite(model):
                    raise TrainingError(
                        f"Model weights became non-finite at epoch {epoch}, "
                        f"batch {batch_index}. Training stopped. "
                        f"{MODEL_PATH.name} was not written."
                    )

            batch_count = int(images.shape[0])
            total_loss += float(loss.detach()) * batch_count
            image_count += batch_count

    if image_count != expected_count:
        phase = "training" if training else "validation"
        raise TrainingError(
            f"Epoch {epoch} {phase} saw {image_count} images. Expected {expected_count}."
        )
    return total_loss / image_count


def training_config(best_epoch: int, best_val_loss: float) -> dict:
    return {
        "model": "UNet",
        "category": "bottle",
        "base_channels": BASE_CHANNELS,
        "image_size": IMAGE_SIZE,
        "device": str(DEVICE),
        "official_mvtec_benchmark": False,
        "data_note": DATA_NOTE,
        "split_file": str(SPLIT_PATH),
        "seed": SEED,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "loss": LOSS_NAME,
        "dice_smooth": DICE_SMOOTH,
        "epoch_limit": EPOCHS,
        "epochs_completed": EPOCHS,
        "split_sizes": {
            "train": TRAIN_COUNT,
            "validation": VAL_COUNT,
            "test": TEST_COUNT,
        },
        "test_samples_used_for_training": False,
        "test_samples_used_for_threshold_selection": False,
        "test_samples_used_for_checkpoint_selection": False,
        "checkpoint_selected_by": "lowest validation loss",
        "best_epoch": best_epoch,
        "best_validation_loss": best_val_loss,
    }


def train() -> None:
    if SEED != 42:
        raise TrainingError(f"Expected shared seed 42, found {SEED}.")

    set_seed(SEED)
    print("VisionInspect AI - bottle U-Net training", flush=True)
    print(f"Device: {DEVICE}", flush=True)
    if torch.cuda.is_available():
        print("CUDA is available on this machine. This training run still uses the CPU.", flush=True)
    print(DATA_NOTE, flush=True)
    print(
        f"Epoch limit: {EPOCHS}  batch size: {BATCH_SIZE}  "
        f"optimizer: Adam  learning rate: {LEARNING_RATE}  loss: {LOSS_NAME}",
        flush=True,
    )

    train_loader, val_loader = load_train_and_validation()
    print(f"Training images: {TRAIN_COUNT}", flush=True)
    print(f"Validation images: {VAL_COUNT}", flush=True)
    print(f"Held-out test images, not loaded: {TEST_COUNT}", flush=True)

    model = UNet(base_channels=BASE_CHANNELS).to(DEVICE)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    best_state: dict[str, torch.Tensor] | None = None
    best_loss = float("inf")
    best_epoch: int | None = None

    with LOG_PATH.open("w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "is_best"])

        for epoch in range(1, EPOCHS + 1):
            train_loss = run_epoch(
                model, train_loader, criterion, optimizer, epoch, TRAIN_COUNT
            )
            val_loss = run_epoch(
                model, val_loader, criterion, None, epoch, VAL_COUNT
            )
            require_finite("Training loss", train_loss, epoch)
            require_finite("Validation loss", val_loss, epoch)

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

    if best_state is None or best_epoch is None or not math.isfinite(best_loss):
        raise TrainingError(
            f"Training ended without a finite validation checkpoint. "
            f"{MODEL_PATH.name} was not written."
        )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model_state_dict": best_state,
        "architecture": "UNet",
        "category": "bottle",
        "base_channels": BASE_CHANNELS,
        "image_size": IMAGE_SIZE,
        "normalization": "resize_128_totensor_0_1",
        "mask_encoding": "nearest_128_binary_0_1",
        "seed": SEED,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "loss": LOSS_NAME,
        "epoch_limit": EPOCHS,
        "train_count": TRAIN_COUNT,
        "val_count": VAL_COUNT,
        "test_count_held_out": TEST_COUNT,
        "best_epoch": best_epoch,
        "best_val_loss": best_loss,
        "checkpoint_selected_by": "lowest validation loss",
        "official_mvtec_benchmark": False,
        "test_samples_used_for_training_threshold_or_checkpoint": False,
        "data_note": DATA_NOTE,
    }
    temporary_model = MODEL_PATH.with_suffix(".pt.tmp")
    torch.save(checkpoint, temporary_model)
    temporary_model.replace(MODEL_PATH)

    config = training_config(best_epoch, best_loss)
    temporary_config = CONFIG_PATH.with_suffix(".json.tmp")
    temporary_config.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    temporary_config.replace(CONFIG_PATH)

    print(
        f"Best validation loss: {best_loss:.6f} at epoch {best_epoch}",
        flush=True,
    )
    print(f"Saved training log: {LOG_PATH}", flush=True)
    print(f"Saved training config: {CONFIG_PATH}", flush=True)
    print(f"Saved model: {MODEL_PATH}", flush=True)


def main() -> None:
    try:
        train()
    except (TrainingError, SegmentationDataError) as exc:
        print(f"Error: {exc}", file=sys.stderr, flush=True)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
