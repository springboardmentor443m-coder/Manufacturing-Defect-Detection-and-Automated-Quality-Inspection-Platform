
from pathlib import Path
from functools import lru_cache
import uuid

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import (
    wide_resnet50_2,
    Wide_ResNet50_2_Weights,
)
from torchvision import transforms

from app.core.config import BASE_DIR, UPLOAD_DIR


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

MODEL_DIR = BASE_DIR / "trained_models" / "patchcore"

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper"
]

DEVICE = torch.device("cpu")

IMAGE_SIZE = 256
FEATURE_SIZE = 32

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]

preprocess = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(MEAN, STD),
])


# --------------------------------------------------
# LOAD PRETRAINED BACKBONE
# --------------------------------------------------

class PatchCoreEngine:

    def __init__(self):
        self.features = {}

        self.backbone = wide_resnet50_2(
            weights=Wide_ResNet50_2_Weights.IMAGENET1K_V2
        )

        self.backbone.eval()
        self.backbone.to(DEVICE)

        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

        self.backbone.layer2.register_forward_hook(
            self._save_layer2
        )

        self.backbone.layer3.register_forward_hook(
            self._save_layer3
        )

        self.memory_banks = {}

    def _save_layer2(self, module, inputs, output):
        self.features["layer2"] = output

    def _save_layer3(self, module, inputs, output):
        self.features["layer3"] = output

    def load_memory_bank(self, category):

        if category not in CATEGORIES:
            raise ValueError(f"Unsupported category: {category}")

        if category not in self.memory_banks:

            bank_path = (
                MODEL_DIR / category / "memory_bank.npy"
            )

            if not bank_path.exists():
                raise FileNotFoundError(
                    f"Memory bank not found: {bank_path}"
                )

            bank = np.load(bank_path)

            if bank.shape != (5000, 1536):
                raise ValueError(
                    f"Unexpected memory bank shape for {category}: "
                    f"{bank.shape}"
                )

            self.memory_banks[category] = torch.from_numpy(
                bank.astype(np.float32)
            ).to(DEVICE)

        return self.memory_banks[category]

    @torch.inference_mode()
    def predict(self, image_path, category):

        memory_bank = self.load_memory_bank(category)

        image = Image.open(image_path).convert("RGB")
        original_size = image.size

        input_tensor = preprocess(image).unsqueeze(0).to(DEVICE)

        self.features.clear()
        self.backbone(input_tensor)

        layer2 = self.features["layer2"]
        layer3 = self.features["layer3"]

        layer3 = F.interpolate(
            layer3,
            size=layer2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        combined_features = torch.cat(
            [layer2, layer3],
            dim=1
        )

        # Shape: [1024, 1536]
        patches = combined_features[0].permute(
            1, 2, 0
        ).reshape(-1, 1536).contiguous()

        # Nearest-neighbor distance to the category memory bank.
        # Chunking limits CPU memory use.
        nearest_distances = []

        for start in range(0, patches.shape[0], 128):

            patch_chunk = patches[start:start + 128]

            distances = torch.cdist(
                patch_chunk,
                memory_bank,
                p=2
            )

            nearest_distances.append(
                distances.min(dim=1).values
            )

        patch_scores = torch.cat(nearest_distances)

        score_map = patch_scores.reshape(
            FEATURE_SIZE, FEATURE_SIZE
        )

        anomaly_score = float(score_map.max().item())

        # Resize anomaly map to the input image dimensions.
        heatmap = F.interpolate(
            score_map.unsqueeze(0).unsqueeze(0),
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )[0, 0].cpu().numpy()

        # Normalize for visualization only.
        minimum = float(heatmap.min())
        maximum = float(heatmap.max())

        if maximum > minimum:
            normalized = (heatmap - minimum) / (maximum - minimum)
        else:
            normalized = np.zeros_like(heatmap)

        # Simple RGB heatmap.
        red = np.clip(1.5 * normalized, 0, 1)
        blue = np.clip(1.5 * (1 - normalized), 0, 1)
        green = np.clip(1 - np.abs(normalized - 0.5) * 2, 0, 1)

        rgb = np.stack([red, green, blue], axis=-1)
        rgb = (rgb * 255).astype(np.uint8)

        heatmap_image = Image.fromarray(rgb).resize(
            original_size,
            Image.Resampling.BILINEAR
        )

        heatmap_name = f"{uuid.uuid4().hex}_patchcore_heatmap.png"
        heatmap_path = UPLOAD_DIR / heatmap_name
        heatmap_image.save(heatmap_path)

        return {
            "anomaly_score": anomaly_score,
            "heatmap_path": str(heatmap_path),
            "model": "PatchCore",
            "status": "completed"
        }


# Load backbone only once.
@lru_cache(maxsize=1)
def get_patchcore_engine():
    return PatchCoreEngine()


def run_patchcore(image_path: str, category: str) -> dict:

    if category not in CATEGORIES:
        raise ValueError(
            f"Invalid category. Choose one of: {', '.join(CATEGORIES)}"
        )

    engine = get_patchcore_engine()

    return engine.predict(image_path, category)
