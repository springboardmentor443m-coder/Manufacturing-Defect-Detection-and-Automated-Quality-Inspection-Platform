
import cv2
import numpy as np
import torch

from src.models.unet import UNetPredictor


# Load the trained model once when the service starts.
predictor = UNetPredictor()

THRESHOLD = 0.5


def inspect_image(image_path: str):

    # Read original image.
    original = cv2.imread(image_path)

    if original is None:
        raise ValueError("Unable to read uploaded image.")

    original_height, original_width = original.shape[:2]

    # Convert BGR to RGB and resize exactly as during training.
    resized = cv2.resize(
        original,
        (predictor.image_size, predictor.image_size),
        interpolation=cv2.INTER_LINEAR
    )

    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    # Convert image to tensor: [1, 3, 256, 256].
    image_array = rgb.astype(np.float32) / 255.0

    image_tensor = torch.from_numpy(
        image_array.copy()
    ).permute(2, 0, 1).unsqueeze(0)

    # Run U-Net prediction.
    probability_map = predictor.predict(image_tensor)

    # Convert probability map into binary mask.
    binary_mask = (
        probability_map >= THRESHOLD
    ).astype(np.uint8)

    # Resize mask to original image dimensions.
    original_mask = cv2.resize(
        binary_mask,
        (original_width, original_height),
        interpolation=cv2.INTER_NEAREST
    )

    # Calculate predicted defect area in pixels.
    defect_area_pixels = int(np.count_nonzero(original_mask))

    defect_area_percentage = (
        defect_area_pixels / (original_height * original_width)
    ) * 100

    # Find connected defect regions.
    count, labels, stats, centroids = (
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
            defect_area_percentage, 4
        ),
        "regions": regions,
        "model": "Bottle U-Net",
        "model_epoch": predictor.epoch,
        "threshold": THRESHOLD
    }
