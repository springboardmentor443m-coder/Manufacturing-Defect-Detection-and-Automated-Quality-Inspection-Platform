
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.train_unet import DefectDataset
from backend.ml.unet_model import UNet


DATA_DIR = PROJECT_ROOT / "backend" / "models" / "dataset"
MODEL_PATH = PROJECT_ROOT / "backend" / "models" / "unet_best.pth"

DEVICE = torch.device("cpu")
THRESHOLD = 0.5

df = pd.read_csv(DATA_DIR / "validation.csv")

model = UNet().to(DEVICE)
model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)
model.eval()

results = []

for product in ["bottle", "cable", "hazelnut", "metal_nut"]:

    product_df = df[df["product"] == product].reset_index(drop=True)

    dataset = DefectDataset(
        DATA_DIR / "validation.csv"
    )

    # Keep only this product's samples
    dataset.df = product_df

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False
    )

    tp = fp = fn = 0
    dice_scores = []
    iou_scores = []
    normal_fp_areas = []

    with torch.no_grad():

        for images, masks in loader:

            logits = model(images.to(DEVICE))
            predictions = (
                torch.sigmoid(logits) >= THRESHOLD
            ).cpu().numpy().astype(bool)

            targets = masks.numpy().astype(bool)

            pred = predictions[0, 0]
            target = targets[0, 0]

            intersection = np.logical_and(pred, target).sum()
            union = np.logical_or(pred, target).sum()

            tp += intersection
            fp += np.logical_and(pred, ~target).sum()
            fn += np.logical_and(~pred, target).sum()

            if target.any():

                dice = (
                    2 * intersection /
                    (pred.sum() + target.sum() + 1e-8)
                )

                iou = intersection / (union + 1e-8)

                dice_scores.append(dice)
                iou_scores.append(iou)

            else:
                normal_fp_areas.append(pred.mean() * 100)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    results.append({
        "Product": product,
        "Pixel Precision": precision,
        "Pixel Recall": recall,
        "Mean Defect Dice": np.mean(dice_scores),
        "Mean Defect IoU": np.mean(iou_scores),
        "Normal FP Area (%)": (
            np.mean(normal_fp_areas)
            if normal_fp_areas else 0
        )
    })


result_df = pd.DataFrame(results)

print("\n========== PRODUCT-WISE U-NET RESULTS ==========")
print(result_df.round(4).to_string(index=False))

output_path = PROJECT_ROOT / "backend" / "models" / "unet_product_metrics.csv"

result_df.to_csv(output_path, index=False)

print("\nMetrics saved to:", output_path)
