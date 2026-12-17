
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ML.bottle_data import (
    load_test_images,
    build_transform,
    read_dataset_root,
    bottle_root,
)
from ML.patchcore import PatchCore


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODEL_PATH = ROOT / "models" / "bottle_patchcore.pt"
OUTPUT_DIR = ROOT / "results" / "patchcore_99_threshold"
COMPARISON_DIR = OUTPUT_DIR / "comparisons"

IMAGE_THRESHOLD = 0.47316724
PIXEL_THRESHOLD = 0.31928664237260795


def load_image_tensor(path):
    with Image.open(path) as image:
        return build_transform()(
            image.convert("RGB")
        ).unsqueeze(0)


def load_mask(path, size):
    if path is None or not path.exists():
        return np.zeros(size, dtype=np.uint8)

    with Image.open(path) as image:
        mask = image.convert("L").resize(
            (size[1], size[0]),
            Image.Resampling.NEAREST,
        )

    return (np.asarray(mask) > 0).astype(np.uint8)


def save_comparison(image_path, heatmap, mask_path, output_path):
    import matplotlib.pyplot as plt

    with Image.open(image_path) as image:
        original = image.convert("RGB")

    normalized = (
        (heatmap - heatmap.min())
        / (heatmap.max() - heatmap.min() + 1e-8)
    )

    heatmap_image = Image.fromarray(
        np.uint8(255 * normalized)
    ).resize(original.size)

    figure, axes = plt.subplots(1, 3, figsize=(12, 4))

    axes[0].imshow(original)
    axes[0].set_title("Original")

    axes[1].imshow(original)
    axes[1].imshow(heatmap_image, cmap="jet", alpha=0.45)
    axes[1].set_title("PatchCore Heatmap")

    if mask_path is not None and mask_path.exists():
        with Image.open(mask_path) as mask:
            axes[2].imshow(mask.convert("L"), cmap="gray")
        axes[2].set_title("Ground Truth")
    else:
        axes[2].imshow(original)
        axes[2].set_title("No Ground Truth")

    for axis in axes:
        axis.axis("off")

    figure.tight_layout()
    figure.savefig(output_path, dpi=140)
    plt.close(figure)


def main():
    print("=" * 65)
    print("PATCHCORE - 99TH PERCENTILE PIXEL THRESHOLD EVALUATION")
    print("=" * 65)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    dataset_root = read_dataset_root(ROOT)
    category_root = bottle_root(dataset_root)
    test_images = load_test_images(category_root)

    model = PatchCore(device=str(DEVICE))
    model.load_memory_bank(MODEL_PATH)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    COMPARISON_DIR.mkdir(parents=True, exist_ok=True)

    image_true = []
    image_pred = []
    image_scores = []

    pixel_true = []
    pixel_scores = []
    pixel_pred = []

    start_time = time.time()

    print(f"\nTest images: {len(test_images)}")
    print(f"Device: {DEVICE}")
    print(f"Image threshold: {IMAGE_THRESHOLD:.8f}")
    print(f"Pixel threshold: {PIXEL_THRESHOLD:.8f}")
    print("\nEvaluating...")

    with torch.inference_mode():
        for index, item in enumerate(test_images, start=1):
            image_path = item.path
            tensor = load_image_tensor(image_path).to(DEVICE)

            output = model.predict(tensor)

            heatmap = output["heatmaps"][0, 0].cpu().numpy()
            image_score = float(output["anomaly_scores"][0].item())

            image_prediction = int(
                image_score > IMAGE_THRESHOLD
            )

            image_true.append(int(item.label))
            image_pred.append(image_prediction)
            image_scores.append(image_score)

            mask = load_mask(item.mask_path, heatmap.shape)

            pixel_true.extend(mask.reshape(-1).tolist())
            pixel_scores.extend(heatmap.reshape(-1).tolist())
            pixel_pred.extend(
                (heatmap > PIXEL_THRESHOLD)
                .astype(np.uint8)
                .reshape(-1)
                .tolist()
            )

            if index <= 4:
                output_path = (
                    COMPARISON_DIR
                    / f"{item.defect_type}_{image_path.stem}.png"
                )

                save_comparison(
                    image_path,
                    heatmap,
                    item.mask_path,
                    output_path,
                )

            if index % 10 == 0 or index == len(test_images):
                print(
                    f"[{index}/{len(test_images)}] "
                    f"{image_path.name}"
                )

    image_true = np.asarray(image_true)
    image_pred = np.asarray(image_pred)
    image_scores = np.asarray(image_scores)

    pixel_true = np.asarray(pixel_true)
    pixel_scores = np.asarray(pixel_scores)
    pixel_pred = np.asarray(pixel_pred)

    image_metrics = {
        "accuracy": float(accuracy_score(image_true, image_pred)),
        "precision": float(
            precision_score(image_true, image_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(image_true, image_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(image_true, image_pred, zero_division=0)
        ),
        "auroc": float(roc_auc_score(image_true, image_scores)),
        "confusion_matrix": confusion_matrix(
            image_true, image_pred
        ).tolist(),
    }

    pixel_metrics = {
        "accuracy": float(accuracy_score(pixel_true, pixel_pred)),
        "precision": float(
            precision_score(pixel_true, pixel_pred, zero_division=0)
        ),
        "recall": float(
            recall_score(pixel_true, pixel_pred, zero_division=0)
        ),
        "f1": float(
            f1_score(pixel_true, pixel_pred, zero_division=0)
        ),
        "auroc": float(roc_auc_score(pixel_true, pixel_scores)),
        "confusion_matrix": confusion_matrix(
            pixel_true, pixel_pred
        ).tolist(),
    }

    report = {
        "model": "PatchCore",
        "experiment": "99th percentile pixel threshold",
        "test_images": len(test_images),
        "image_threshold": IMAGE_THRESHOLD,
        "pixel_threshold": PIXEL_THRESHOLD,
        "image_level": image_metrics,
        "pixel_level": pixel_metrics,
        "evaluation_seconds": time.time() - start_time,
        "note": (
            "Exploratory threshold comparison. The 99th percentile "
            "was selected using normal validation images. Test masks "
            "were used only for this evaluation."
        ),
    }

    json_path = OUTPUT_DIR / "metrics.json"
    text_path = OUTPUT_DIR / "metrics.txt"

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    with text_path.open("w", encoding="utf-8") as file:
        file.write(
            "PATCHCORE 99TH PERCENTILE THRESHOLD EVALUATION\n\n"
        )
        file.write(f"Test images: {len(test_images)}\n")
        file.write(f"Image threshold: {IMAGE_THRESHOLD}\n")
        file.write(f"Pixel threshold: {PIXEL_THRESHOLD}\n\n")

        file.write("IMAGE-LEVEL METRICS\n")
        for name, value in image_metrics.items():
            file.write(f"{name}: {value}\n")

        file.write("\nPIXEL-LEVEL METRICS\n")
        for name, value in pixel_metrics.items():
            file.write(f"{name}: {value}\n")

    print("\nIMAGE-LEVEL RESULTS")
    for name, value in image_metrics.items():
        print(f"{name}: {value}")

    print("\nPIXEL-LEVEL RESULTS")
    for name, value in pixel_metrics.items():
        print(f"{name}: {value}")

    print(f"\nTime: {report['evaluation_seconds']:.2f} seconds")
    print(f"Metrics saved: {json_path}")
    print(f"Text report saved: {text_path}")
    print(f"Comparisons saved: {COMPARISON_DIR}")

    print("\nPATCHCORE 99TH PERCENTILE EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
