
import csv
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

MODEL_PATH = ROOT / "models" / "bottle_patchcore.pt"
OUTPUT_DIR = ROOT / "results" / "patchcore"
OUTPUT_PATH = OUTPUT_DIR / "threshold_experiment.csv"

BATCH_SIZE = 4
MAX_MEMORY = 5000

PERCENTILES = [95, 97, 98, 99, 99.5, 99.9]


def main():
    print("=" * 65)
    print("PATCHCORE PIXEL THRESHOLD EXPERIMENT")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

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

    validation_scores = []
    start_time = time.time()

    print(f"\nValidation images: {len(validation_dataset)}")
    print(f"Device: {DEVICE}")
    print("\nCalculating validation anomaly maps...")

    with torch.inference_mode():
        for index, images in enumerate(validation_loader, start=1):
            output = model.predict(images)

            maps = output["heatmaps"].cpu().numpy()
            validation_scores.extend(maps.reshape(-1).tolist())

            print(
                f"Processed batch {index}/"
                f"{len(validation_loader)}"
            )

    validation_scores = np.asarray(
        validation_scores,
        dtype=np.float64,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rows = []

    print("\nThreshold experiment:")
    print("-" * 55)

    for percentile in PERCENTILES:
        threshold = float(
            np.percentile(validation_scores, percentile)
        )

        false_positive_rate = float(
            np.mean(validation_scores > threshold)
        )

        rows.append({
            "percentile": percentile,
            "pixel_threshold": threshold,
            "validation_false_positive_pixel_rate": (
                false_positive_rate
            ),
        })

        print(
            f"Percentile: {percentile:5} | "
            f"Threshold: {threshold:.8f} | "
            f"Normal pixels flagged: "
            f"{false_positive_rate * 100:.4f}%"
        )

    with OUTPUT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "percentile",
                "pixel_threshold",
                "validation_false_positive_pixel_rate",
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    elapsed = time.time() - start_time

    print("\n" + "=" * 65)
    print("THRESHOLD EXPERIMENT COMPLETED")
    print("=" * 65)
    print(f"Validation pixels analyzed: {len(validation_scores)}")
    print(f"Time taken: {elapsed:.2f} seconds")
    print(f"Results saved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
