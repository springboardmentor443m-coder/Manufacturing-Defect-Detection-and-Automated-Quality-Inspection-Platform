
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
from PIL import Image
import numpy as np

DATASET = Path(r"C:\Users\tuvis\Downloads\archive (6)")

cases = [
    ("Normal", "good", "000.png", None),
    ("Scratch", "scratch", "000.png", "000_mask.png")
]

fig, axes = plt.subplots(2, 2, figsize=(9, 8))

for row, (label, category, filename, mask_name) in enumerate(cases):

    image_path = DATASET / "metal_nut" / "test" / category / filename
    image = Image.open(image_path).convert("RGB")

    axes[row, 0].imshow(image)
    axes[row, 0].set_title(f"{label} - Original")
    axes[row, 0].axis("off")

    if mask_name:
        mask_path = (
            DATASET / "metal_nut" / "ground_truth" /
            category / mask_name
        )
        mask = Image.open(mask_path).convert("L")
        mask_array = np.array(mask)

        axes[row, 1].imshow(mask_array, cmap="gray")
        axes[row, 1].set_title("Ground Truth Mask")

        print(
            label,
            "Ground-truth defect area:",
            round(np.mean(mask_array > 0) * 100, 2),
            "%"
        )
    else:
        axes[row, 1].imshow(np.zeros((256, 256)), cmap="gray")
        axes[row, 1].set_title("Expected Empty Mask")

    axes[row, 1].axis("off")

plt.tight_layout()

output = PROJECT_ROOT / "backend" / "models" / "metal_nut_ground_truth.png"
plt.savefig(output, dpi=150)
plt.close()

print("Saved:", output)
