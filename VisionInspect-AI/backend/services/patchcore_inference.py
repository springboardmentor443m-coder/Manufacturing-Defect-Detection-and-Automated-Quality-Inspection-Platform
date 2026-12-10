
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from pathlib import Path
from PIL import Image
from torchvision import transforms


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MEMORY_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "bottle_patchcore"
    / "normal_memory_bank.pt"
)

IMAGE_SIZE = 256
FEATURE_DIM = 384

# Calibrated using the 31 normal validation images.
ANOMALY_THRESHOLD = 2.45992374420166
MIN_REGION_AREA = 230

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# --------------------------------------------------
# 2. IMAGE PREPROCESSING
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        interpolation=transforms.InterpolationMode.BILINEAR
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 3. LOAD RESNET18 FEATURE EXTRACTOR
# --------------------------------------------------

resnet = models.resnet18(
    weights=models.ResNet18_Weights.DEFAULT
)

feature_extractor = nn.Sequential(
    *list(resnet.children())[:-2]
).to(DEVICE)

feature_extractor.eval()

feature_outputs = {}


def capture_layer(name):
    def hook(module, inputs, output):
        feature_outputs[name] = output

    return hook


feature_extractor[5].register_forward_hook(
    capture_layer("layer2")
)

feature_extractor[6].register_forward_hook(
    capture_layer("layer3")
)


# --------------------------------------------------
# 4. LOAD NORMAL MEMORY BANK
# --------------------------------------------------

if not MEMORY_PATH.exists():
    raise FileNotFoundError(
        f"PatchCore memory bank not found: {MEMORY_PATH}"
    )

memory_data = torch.load(
    MEMORY_PATH,
    map_location="cpu",
    weights_only=True
)

memory_bank = memory_data["memory_bank"].float()

if memory_bank.ndim != 2 or memory_bank.shape[1] != FEATURE_DIM:
    raise ValueError(
        f"Unexpected memory bank shape: {memory_bank.shape}"
    )

print(
    f"PatchCore loaded: {tuple(memory_bank.shape)} "
    f"on {DEVICE}"
)


# --------------------------------------------------
# 5. EXTRACT IMAGE FEATURES
# --------------------------------------------------

def extract_features(image_path):

    image = Image.open(image_path).convert("RGB")

    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    feature_outputs.clear()

    with torch.inference_mode():

        feature_extractor(input_tensor)

        layer2 = feature_outputs["layer2"]
        layer3 = feature_outputs["layer3"]

        layer3 = F.interpolate(
            layer3,
            size=layer2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        combined = torch.cat(
            [layer2, layer3],
            dim=1
        )

        query_patches = combined.permute(
            0, 2, 3, 1
        ).reshape(-1, FEATURE_DIM)

    return query_patches.float()


# --------------------------------------------------
# 6. CALCULATE PATCH ANOMALY SCORES
# --------------------------------------------------

def calculate_anomaly_map(query_patches):

    query = query_patches.to(DEVICE)

    query_squared = (
        query ** 2
    ).sum(dim=1, keepdim=True)

    nearest_distances = torch.full(
        (query.shape[0],),
        float("inf"),
        device=DEVICE
    )

    BANK_CHUNK = 4096

    with torch.inference_mode():

        for start in range(
            0,
            len(memory_bank),
            BANK_CHUNK
        ):

            bank_chunk = memory_bank[
                start:start + BANK_CHUNK
            ].to(DEVICE)

            bank_squared = (
                bank_chunk ** 2
            ).sum(dim=1).unsqueeze(0)

            distances_squared = (
                query_squared
                + bank_squared
                - 2 * torch.matmul(
                    query,
                    bank_chunk.T
                )
            )

            distances_squared = torch.clamp(
                distances_squared,
                min=0
            )

            chunk_minimum = (
                distances_squared.min(dim=1).values
            )

            nearest_distances = torch.minimum(
                nearest_distances,
                chunk_minimum
            )

            del bank_chunk
            del bank_squared
            del distances_squared

        nearest_distances = torch.sqrt(
            nearest_distances
        )

        anomaly_map = nearest_distances.reshape(
            1, 1, 32, 32
        )

        anomaly_map = F.interpolate(
            anomaly_map,
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False
        )

    return anomaly_map.squeeze().cpu().numpy()


# --------------------------------------------------
# 7. COMPLETE PATCHCORE INSPECTION
# --------------------------------------------------

def inspect_image(image_path):

    original = cv2.imread(str(image_path))

    if original is None:
        raise ValueError(
            "Unable to read uploaded image."
        )

    original_height, original_width = original.shape[:2]

    query_patches = extract_features(image_path)

    probability_map = calculate_anomaly_map(
        query_patches
    )

    # Generate binary defect mask at 256x256.
    binary_mask = (
        probability_map >= ANOMALY_THRESHOLD
    ).astype(np.uint8)

    # Remove small connected regions.
    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            binary_mask,
            connectivity=8
        )
    )

    filtered_mask = np.zeros_like(binary_mask)

    for index in range(1, count):
        area = stats[index, cv2.CC_STAT_AREA]

        if area >= MIN_REGION_AREA:
            filtered_mask[labels == index] = 1

    # Resize filtered mask to original dimensions.
    original_mask = cv2.resize(
        filtered_mask,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST
    )

    defect_area_pixels = int(
        np.count_nonzero(original_mask)
    )

    defect_area_percentage = (
        defect_area_pixels
        / (original_height * original_width)
    ) * 100

    # Extract final connected regions.
    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            original_mask,
            connectivity=8
        )
    )

    regions = []

    for index in range(1, count):
        x, y, width, height, area = stats[index]

        regions.append({
            "x": int(x),
            "y": int(y),
            "width": int(width),
            "height": int(height),
            "area_pixels": int(area)
        })
    return {
        "probability_map": probability_map,
        "mask": original_mask,
        "defect_area_pixels": defect_area_pixels,
        "defect_area_percentage": round(
            defect_area_percentage,
            4
        ),
        "regions": regions,
        "model": "Bottle PatchCore",
        "model_epoch": None,
        "threshold": ANOMALY_THRESHOLD
    }
