
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import matplotlib.pyplot as plt
from PIL import Image

from backend.predictor import predict_anomaly

DATASET = Path(r"C:\Users\tuvis\Downloads\archive (6)")

cases = [
    (
        "Normal metal nut",
        DATASET / "metal_nut" / "test" / "good" / "000.png"
    ),
    (
        "Metal nut scratch",
        DATASET / "metal_nut" / "test" / "scratch" / "000.png"
    )
]

fig, axes = plt.subplots(2, 3, figsize=(12, 8))

for row, (label, image_path) in enumerate(cases):

    if not image_path.exists():
        raise FileNotFoundError(image_path)

    image = Image.open(image_path).convert("RGB")

    result = predict_anomaly(image, "metal_nut")

    mask = np.array(result["segmentation_mask"])
    heatmap = np.array(result["heatmap"])

    axes[row, 0].imshow(image)
    axes[row, 0].set_title(f"{label}\nOriginal")

    axes[row, 1].imshow(heatmap, cmap="jet")
    axes[row, 1].set_title(
        f"PatchCore heatmap\n{result['prediction']}"
    )

    axes[row, 2].imshow(mask, cmap="gray", vmin=0, vmax=255)
    axes[row, 2].set_title("U-Net segmentation")

    for ax in axes[row]:
        ax.axis("off")

plt.tight_layout()

output_path = (
    PROJECT_ROOT / "backend" / "models" /
    "integrated_metal_nut_test.png"
)

plt.savefig(output_path, dpi=150)
plt.close()

print("Visualization saved:", output_path)
