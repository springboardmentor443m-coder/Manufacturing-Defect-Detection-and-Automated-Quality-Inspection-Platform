
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from backend.ml.train_unet import DefectDataset
from backend.ml.unet_model import UNet


# Configuration
DATA_DIR = PROJECT_ROOT / "backend" / "models" / "dataset"
MODEL_PATH = PROJECT_ROOT / "backend" / "models" / "unet_best.pth"

OUTPUT_PATH = (
    PROJECT_ROOT / "backend" / "models" / "unet_visualizations.png"
)

DEVICE = torch.device("cpu")
THRESHOLD = 0.5

# Load validation data
csv_path = DATA_DIR / "validation.csv"
df = pd.read_csv(csv_path)

dataset = DefectDataset(csv_path)

# Load trained U-Net
model = UNet().to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()

products = ["bottle", "cable", "hazelnut", "metal_nut"]

fig, axes = plt.subplots(
    len(products) * 2,
    3,
    figsize=(12, 28)
)

row_index = 0

for product in products:

    for defect_type in ["good", None]:

        if defect_type == "good":
            selected = df[
                (df["product"] == product)
                & (df["defect_type"] == "good")
            ]
            title = f"{product} - Normal"

        else:
            selected = df[
                (df["product"] == product)
                & (df["label"] == 1)
            ]
            title = f"{product} - Defective"

        if selected.empty:
            continue

        # Select one sample
        csv_index = selected.index[0]

        dataset_index = df.index.get_loc(csv_index)

        image_tensor, ground_truth = dataset[dataset_index]

        # Predict
        with torch.no_grad():

            logits = model(
                image_tensor.unsqueeze(0).to(DEVICE)
            )

            probability = torch.sigmoid(logits)[0, 0]

            prediction = (
                probability >= THRESHOLD
            ).float().numpy()

        # Load original image for display
        image_path = selected.iloc[0]["image_path"]

        original = Image.open(
            image_path
        ).convert("RGB").resize((256, 256))

        ground_truth = ground_truth.squeeze(0).numpy()

        # Display original image
        axes[row_index, 0].imshow(original)
        axes[row_index, 0].set_title(
            f"{title}\nOriginal Image"
        )

        # Display ground truth
        axes[row_index, 1].imshow(
            ground_truth,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[row_index, 1].set_title("Ground Truth Mask")

        # Display prediction
        axes[row_index, 2].imshow(
            prediction,
            cmap="gray",
            vmin=0,
            vmax=1
        )

        axes[row_index, 2].set_title(
            f"U-Net Prediction (threshold={THRESHOLD})"
        )

        for col in range(3):
            axes[row_index, col].axis("off")

        row_index += 1


# Hide unused rows
for row in range(row_index, len(products) * 2):
    for col in range(3):
        axes[row, col].axis("off")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH,
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("Visualization saved successfully!")
print("Location:", OUTPUT_PATH)
