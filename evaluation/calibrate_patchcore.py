
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ML.bottle_data import (
    BottleImageDataset,
    build_transform,
    read_dataset_root,
    bottle_root,
    split_normal_training_images,
)
from ML.patchcore import PatchCore


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 4
MAX_MEMORY = 5000
MODEL_PATH = ROOT / "models" / "bottle_patchcore.pt"
OUTPUT_DIR = ROOT / "results" / "patchcore"
THRESHOLD_PATH = OUTPUT_DIR / "thresholds.json"


def main():
    print("=" * 60)
    print("PATCHCORE VALIDATION AND THRESHOLD CALIBRATION")
    print("=" * 60)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    dataset_root = read_dataset_root(ROOT)
    category_root = bottle_root(dataset_root)

    _, validation_paths = split_normal_training_images(category_root)

    validation_dataset = BottleImageDataset(
        validation_paths,
        build_transform(),
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    model = PatchCore(device=str(DEVICE))
    model.load_memory_bank(MODEL_PATH)

    image_scores = []
    pixel_scores = []

    start_time = time.time()

    print(f"\nValidation images: {len(validation_dataset)}")
    print(f"Device: {DEVICE}")
    print("\nCalculating normal-image anomaly scores...")

    with torch.inference_mode():
        for batch_index, images in enumerate(validation_loader, start=1):
            results = model.predict(images)

            scores = results["anomaly_scores"].cpu().numpy()
            heatmaps = results["heatmaps"].cpu().numpy()

            image_scores.extend(scores.tolist())
            pixel_scores.extend(heatmaps.reshape(-1).tolist())

            print(
                f"Processed batch {batch_index}/"
                f"{len(validation_loader)}"
            )

    image_scores = np.asarray(image_scores, dtype=np.float64)
    pixel_scores = np.asarray(pixel_scores, dtype=np.float64)

    image_threshold = float(np.percentile(image_scores, 95))
    pixel_threshold = float(np.percentile(pixel_scores, 95))

    elapsed = time.time() - start_time

    summary = {
        "model": "PatchCore",
        "category": "bottle",
        "calibration_data": "normal validation images only",
        "validation_images": len(validation_dataset),
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "percentile": 95,
        "image_score_min": float(image_scores.min()),
        "image_score_max": float(image_scores.max()),
        "image_score_mean": float(image_scores.mean()),
        "pixel_score_min": float(pixel_scores.min()),
        "pixel_score_max": float(pixel_scores.max()),
        "pixel_score_mean": float(pixel_scores.mean()),
        "calibration_time_seconds": round(elapsed, 2),
        "device": str(DEVICE),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with THRESHOLD_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nCalibration completed.")
    print(f"Image threshold: {image_threshold:.8f}")
    print(f"Pixel threshold: {pixel_threshold:.8f}")
    print(f"Calibration time: {elapsed:.2f} seconds")
    print(f"\nThresholds saved to: {THRESHOLD_PATH}")

    print("\n" + "=" * 60)
    print("PATCHCORE CALIBRATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
