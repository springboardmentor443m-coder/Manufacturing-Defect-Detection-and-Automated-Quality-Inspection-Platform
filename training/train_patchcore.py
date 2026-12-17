
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import csv
import json
import time

import torch
from torch.utils.data import DataLoader

from ML.bottle_data import (
    BottleImageDataset,
    build_transform,
    read_dataset_root,
    bottle_root,
    split_normal_training_images,
)
from ML.patchcore import PatchCore


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 8
MAX_MEMORY = 5000
NUM_WORKERS = 0
SEED = 42

MODEL_PATH = ROOT / "models" / "bottle_patchcore.pt"
RESULTS_DIR = ROOT / "results" / "patchcore"
LOG_PATH = RESULTS_DIR / "training_log.csv"
SUMMARY_PATH = RESULTS_DIR / "training_summary.json"


def main():
    torch.manual_seed(SEED)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("VISIONINSPECT-AI - PATCHCORE TRAINING")
    print("=" * 60)

    print(f"Device: {DEVICE}")
    print(f"Maximum memory bank size: {MAX_MEMORY}")
    print(f"Batch size: {BATCH_SIZE}")

    dataset_root = read_dataset_root(ROOT)
    category_root = bottle_root(dataset_root)

    train_paths, val_paths = split_normal_training_images(category_root)

    print(f"\nTraining images: {len(train_paths)}")
    print(f"Validation images: {len(val_paths)}")

    transform = build_transform()

    train_dataset = BottleImageDataset(train_paths, transform)
    val_dataset = BottleImageDataset(val_paths, transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
    )

    model = PatchCore(device=str(DEVICE))

    print("\nBuilding normal-image memory bank...")
    start_time = time.time()

    memory_bank = model.build_memory_bank(
        train_loader,
        max_memory=MAX_MEMORY,
    )

    training_seconds = time.time() - start_time

    print("\nMemory bank created successfully.")
    print(f"Memory bank shape: {tuple(memory_bank.shape)}")
    print(f"Training time: {training_seconds:.2f} seconds")

    model.save_memory_bank(MODEL_PATH)

    print(f"\nModel saved: {MODEL_PATH}")

    print("\nChecking validation features...")

    validation_batches = 0
    validation_features = 0

    with torch.inference_mode():
        for images in val_loader:
            features = model.extract_features(images)
            validation_batches += 1
            validation_features += features.numel()

    summary = {
        "model": "PatchCore",
        "category": "bottle",
        "backbone": "ResNet18",
        "device": str(DEVICE),
        "training_images": len(train_paths),
        "validation_images": len(val_paths),
        "batch_size": BATCH_SIZE,
        "maximum_memory_bank_size": MAX_MEMORY,
        "actual_memory_bank_size": int(memory_bank.shape[0]),
        "feature_dimension": int(memory_bank.shape[1]),
        "training_time_seconds": round(training_seconds, 2),
        "validation_batches_checked": validation_batches,
        "validation_feature_values_checked": validation_features,
        "memory_bank_path": str(MODEL_PATH.relative_to(ROOT)),
        "dataset_path": str(dataset_root),
        "seed": SEED,
    }

    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    with LOG_PATH.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "model",
                "training_images",
                "validation_images",
                "memory_bank_size",
                "feature_dimension",
                "training_time_seconds",
                "device",
            ],
        )

        writer.writeheader()
        writer.writerow({
            "model": "PatchCore",
            "training_images": len(train_paths),
            "validation_images": len(val_paths),
            "memory_bank_size": memory_bank.shape[0],
            "feature_dimension": memory_bank.shape[1],
            "training_time_seconds": round(training_seconds, 2),
            "device": str(DEVICE),
        })

    print("\nTraining summary saved:", SUMMARY_PATH)
    print("Training log saved:", LOG_PATH)

    print("\n" + "=" * 60)
    print("PATCHCORE MEMORY BANK BUILD COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
