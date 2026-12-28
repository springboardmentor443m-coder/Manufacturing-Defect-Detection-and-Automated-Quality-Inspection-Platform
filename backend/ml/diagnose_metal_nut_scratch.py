
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import numpy as np
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from backend.model_loader import unet_model, DEVICE

DATASET = Path(r"C:\Users\tuvis\Downloads\archive (6)")

image_path = DATASET / "metal_nut/test/scratch/000.png"
mask_path = DATASET / "metal_nut/ground_truth/scratch/000_mask.png"

image = Image.open(image_path).convert("RGB")
ground_truth = Image.open(mask_path).convert("L").resize(
    (256, 256),
    Image.Resampling.NEAREST
)

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

tensor = transform(image).unsqueeze(0).to(DEVICE)

with torch.no_grad():
    logits = unet_model(tensor)
    probabilities = torch.sigmoid(logits).squeeze().cpu().numpy()

gt = np.array(ground_truth) > 0

print("Maximum probability:", probabilities.max())
print("Mean probability:", probabilities.mean())
print("Ground truth area:", round(gt.mean() * 100, 2), "%")

thresholds = [0.2, 0.3, 0.4, 0.5]

fig, axes = plt.subplots(1, 5, figsize=(18, 4))

axes[0].imshow(gt, cmap="gray")
axes[0].set_title("Ground Truth")

for index, threshold in enumerate(thresholds, start=1):

    predicted = probabilities >= threshold

    tp = np.logical_and(predicted, gt).sum()
    fp = np.logical_and(predicted, ~gt).sum()
    fn = np.logical_and(~predicted, gt).sum()

    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)

    print(
        f"Threshold {threshold}: "
        f"Area={predicted.mean()*100:.2f}%, "
        f"Dice={dice:.4f}, IoU={iou:.4f}"
    )

    axes[index].imshow(predicted, cmap="gray")
    axes[index].set_title(f"Threshold={threshold}")

for ax in axes:
    ax.axis("off")

plt.tight_layout()

output = PROJECT_ROOT / "backend/models/metal_nut_threshold_test.png"
plt.savefig(output, dpi=150)
plt.close()

print("Saved visualization:", output)
