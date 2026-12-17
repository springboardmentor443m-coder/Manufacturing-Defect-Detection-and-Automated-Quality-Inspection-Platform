
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ML.bottle_data import (
    build_transform,
    read_dataset_root,
    bottle_root,
    load_test_images,
    load_binary_mask,
)
from ML.patchcore import PatchCore


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = ROOT / "models" / "bottle_patchcore.pt"
THRESHOLD_PATH = ROOT / "results" / "patchcore" / "thresholds.json"
OUTPUT_DIR = ROOT / "results" / "patchcore"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"

IMAGE_SIZE = 128
NEIGHBORS = 1


def calculate_metrics(y_true, scores, predictions):
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(
            precision_score(y_true, predictions, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, predictions, zero_division=0)
        ),
        "f1": float(
            f1_score(y_true, predictions, zero_division=0)
        ),
        "auroc": float(roc_auc_score(y_true, scores)),
        "confusion_matrix": confusion_matrix(
            y_true, predictions
        ).tolist(),
    }


def save_comparison(
    image,
    ground_truth,
    heatmap,
    prediction,
    score,
    threshold,
    output_path,
):
    figure, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(image)
    axes[0].set_title("Original Image")

    axes[1].imshow(ground_truth, cmap="gray")
    axes[1].set_title("Ground Truth Mask")

    axes[2].imshow(image)
    axes[2].imshow(heatmap, cmap="jet", alpha=0.45)
    axes[2].set_title(
        f"PatchCore: {prediction}\nScore: {score:.4f}"
    )

    for axis in axes:
        axis.axis("off")

    figure.suptitle(f"Image threshold: {threshold:.4f}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=130, bbox_inches="tight")
    plt.close(figure)


def main():
    print("=" * 65)
    print("VISIONINSPECT-AI - PATCHCORE TEST EVALUATION")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    if not THRESHOLD_PATH.exists():
        raise FileNotFoundError(
            f"Threshold file not found: {THRESHOLD_PATH}"
        )

    with THRESHOLD_PATH.open("r", encoding="utf-8") as file:
        thresholds = json.load(file)

    image_threshold = float(thresholds["image_threshold"])
    pixel_threshold = float(thresholds["pixel_threshold"])

    dataset_root = read_dataset_root(ROOT)
    category_root = bottle_root(dataset_root)
    test_items = load_test_images(category_root)

    model = PatchCore(device=str(DEVICE))
    model.load_memory_bank(MODEL_PATH)

    transform = build_transform()

    image_labels = []
    image_scores = []
    image_predictions = []

    pixel_labels = []
    pixel_scores = []
    pixel_predictions = []

    per_image_results = []

    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    start_time = time.time()

    print(f"\nTest images: {len(test_items)}")
    print(f"Device: {DEVICE}")
    print(f"Image threshold: {image_threshold:.8f}")
    print(f"Pixel threshold: {pixel_threshold:.8f}")
    print("\nEvaluating images...")

    for index, item in enumerate(test_items, start=1):
        image_path = item.path
        mask_path = item.mask_path

        with Image.open(image_path) as source:
            original = source.convert("RGB")

        width, height = original.size
        image_tensor = transform(original).unsqueeze(0)

        with torch.inference_mode():
            output = model.predict(
                image_tensor,
                neighbors=NEIGHBORS,
            )

        score = float(output["anomaly_scores"].item())
        heatmap = output["heatmaps"].squeeze().cpu().numpy()

        heatmap_resized = F.interpolate(
            torch.from_numpy(heatmap).float().view(
                1, 1, IMAGE_SIZE, IMAGE_SIZE
            ),
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        ).squeeze().numpy()

        if mask_path is None:
            ground_truth = np.zeros(
                (height, width),
                dtype=np.uint8,
            )
        else:
            ground_truth = load_binary_mask(
                mask_path,
                (height, width),
            )

        image_label = int(item.label)
        image_prediction = int(score > image_threshold)

        binary_heatmap = (
            heatmap_resized > pixel_threshold
        ).astype(np.uint8)

        image_labels.append(image_label)
        image_scores.append(score)
        image_predictions.append(image_prediction)

        pixel_labels.extend(ground_truth.reshape(-1).tolist())
        pixel_scores.extend(heatmap_resized.reshape(-1).tolist())
        pixel_predictions.extend(binary_heatmap.reshape(-1).tolist())

        prediction_name = (
            "defective" if image_prediction else "normal"
        )

        per_image_results.append({
            "filename": image_path.name,
            "defect_type": item.defect_type,
            "ground_truth": (
                "defective" if image_label else "normal"
            ),
            "prediction": prediction_name,
            "anomaly_score": score,
        })

        if index <= 2 or index % 10 == 0 or index == len(test_items):
            print(
                f"[{index}/{len(test_items)}] "
                f"{image_path.name}: {prediction_name}, "
                f"score={score:.6f}"
            )

        if index <= 2:
            safe_name = (
                f"{item.defect_type}_{image_path.stem}.png"
            )

            save_comparison(
                original,
                ground_truth,
                heatmap_resized,
                prediction_name,
                score,
                image_threshold,
                COMPARISON_DIR / safe_name,
            )

    image_labels = np.asarray(image_labels)
    image_scores = np.asarray(image_scores)
    image_predictions = np.asarray(image_predictions)

    pixel_labels = np.asarray(pixel_labels)
    pixel_scores = np.asarray(pixel_scores)
    pixel_predictions = np.asarray(pixel_predictions)

    image_metrics = calculate_metrics(
        image_labels,
        image_scores,
        image_predictions,
    )

    pixel_metrics = calculate_metrics(
        pixel_labels,
        pixel_scores,
        pixel_predictions,
    )

    elapsed = time.time() - start_time

    results = {
        "model": "PatchCore",
        "category": "bottle",
        "backbone": "ResNet18",
        "test_images": len(test_items),
        "defective_images": int(image_labels.sum()),
        "normal_images": int(len(image_labels) - image_labels.sum()),
        "device": str(DEVICE),
        "neighbors": NEIGHBORS,
        "image_threshold": image_threshold,
        "pixel_threshold": pixel_threshold,
        "image_metrics": image_metrics,
        "pixel_metrics": pixel_metrics,
        "evaluation_time_seconds": round(elapsed, 2),
        "per_image_results": per_image_results,
    }

    metrics_path = OUTPUT_DIR / "metrics.json"

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=4)

    summary_path = OUTPUT_DIR / "metrics.txt"

    with summary_path.open("w", encoding="utf-8") as file:
        file.write("VISIONINSPECT-AI - PATCHCORE EVALUATION\n")
        file.write("=" * 55 + "\n\n")
        file.write(f"Test images: {len(test_items)}\n")
        file.write(f"Device: {DEVICE}\n")
        file.write(f"Image threshold: {image_threshold:.8f}\n")
        file.write(f"Pixel threshold: {pixel_threshold:.8f}\n")
        file.write(f"Evaluation time: {elapsed:.2f} seconds\n\n")

        file.write("IMAGE-LEVEL METRICS\n")
        file.write("-" * 35 + "\n")

        for key, value in image_metrics.items():
            file.write(f"{key}: {value}\n")

        file.write("\nPIXEL-LEVEL METRICS\n")
        file.write("-" * 35 + "\n")

        for key, value in pixel_metrics.items():
            file.write(f"{key}: {value}\n")

    print("\n" + "=" * 65)
    print("IMAGE-LEVEL RESULTS")
    print("=" * 65)

    for key, value in image_metrics.items():
        print(f"{key}: {value}")

    print("\n" + "=" * 65)
    print("PIXEL-LEVEL RESULTS")
    print("=" * 65)

    for key, value in pixel_metrics.items():
        print(f"{key}: {value}")

    print(f"\nEvaluation time: {elapsed:.2f} seconds")
    print(f"Metrics saved: {metrics_path}")
    print(f"Text report saved: {summary_path}")
    print(f"Comparisons saved: {COMPARISON_DIR}")

    print("\n" + "=" * 65)
    print("PATCHCORE EVALUATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
