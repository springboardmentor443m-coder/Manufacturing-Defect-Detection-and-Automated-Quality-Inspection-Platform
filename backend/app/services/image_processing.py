"""OpenCV defect localization, heatmap, and overlay generation service."""

from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

from app.core.config import settings
from app.schemas.inspection import BoundingBox

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None


@dataclass
class ProcessedDefectOutputs:
    """Artifacts and pixel-level measurements produced by OpenCV post-processing."""

    mask_path: Path
    heatmap_path: Path
    overlay_path: Path
    defect_area_px: int
    defect_area_pct: float
    region_count: int
    bounding_boxes: List[BoundingBox]


def process_defect_outputs(
    inspection_id: str,
    original_image_path: Path,
    anomaly_map: np.ndarray,
    binary_mask: np.ndarray,
    min_component_area_px: int = 0,
) -> ProcessedDefectOutputs:
    """Compute connected-component bounding boxes, defect area, heatmap, and overlay."""
    if cv2 is None:
        raise RuntimeError(
            "OpenCV (opencv-python) is required for defect post-processing. "
            "Install backend dependencies from requirements.txt."
        )

    mask_bin = (np.asarray(binary_mask) > 0).astype(np.uint8)
    target_h, target_w = mask_bin.shape[:2]
    total_pixels = max(int(target_h * target_w), 1)

    # Extract connected components and optionally filter isolated noise blobs
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)

    min_area = max(int(min_component_area_px), 0)
    if min_area > 0:
        cleaned_mask = np.zeros_like(mask_bin)
        for label_id in range(1, num_labels):
            if int(stats[label_id, cv2.CC_STAT_AREA]) >= min_area:
                cleaned_mask[labels == label_id] = 1
        mask_bin = cleaned_mask

    defect_area_px = int(mask_bin.sum())
    defect_area_pct = round((defect_area_px / total_pixels) * 100.0, 4)
    mask_255 = (mask_bin * 255).astype(np.uint8)

    bounding_boxes: List[BoundingBox] = []
    for label_id in range(1, num_labels):
        x = int(stats[label_id, cv2.CC_STAT_LEFT])
        y = int(stats[label_id, cv2.CC_STAT_TOP])
        w = int(stats[label_id, cv2.CC_STAT_WIDTH])
        h = int(stats[label_id, cv2.CC_STAT_HEIGHT])
        area_px = int(stats[label_id, cv2.CC_STAT_AREA])
        if w > 0 and h > 0 and area_px > 0 and area_px >= min_area:
            bounding_boxes.append(
                BoundingBox(x=x, y=y, width=w, height=h, area_px=area_px)
            )

    bounding_boxes.sort(key=lambda b: b.area_px, reverse=True)

    # Normalize anomaly map to [0, 255] for JET heatmap visualization
    amap = np.asarray(anomaly_map, dtype=np.float32)
    if amap.shape[:2] != (target_h, target_w):
        amap = cv2.resize(amap, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    min_val = float(amap.min())
    max_val = float(amap.max())
    if max_val - min_val > 1e-8:
        norm_map = ((amap - min_val) / (max_val - min_val) * 255.0).astype(np.uint8)
    else:
        norm_map = np.zeros((target_h, target_w), dtype=np.uint8)

    heatmap_bgr = cv2.applyColorMap(norm_map, cv2.COLORMAP_JET)

    # Load and resize original image to match model output resolution (256x256)
    orig_bgr = cv2.imread(str(original_image_path))
    if orig_bgr is None:
        raise RuntimeError(f"Failed to read original image at '{original_image_path}'.")
    orig_resized = cv2.resize(orig_bgr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    # Blend heatmap softly and highlight binary defect mask + bounding boxes
    overlay = cv2.addWeighted(orig_resized, 0.65, heatmap_bgr, 0.35, 0)
    red_tint = np.zeros_like(orig_resized)
    red_tint[:, :] = (0, 0, 255)
    mask_bool = mask_bin > 0
    if mask_bool.any():
        blended_defect = cv2.addWeighted(orig_resized, 0.5, red_tint, 0.5, 0)
        overlay[mask_bool] = blended_defect[mask_bool]

    for box in bounding_boxes:
        cv2.rectangle(
            overlay,
            (box.x, box.y),
            (box.x + box.width, box.y + box.height),
            (0, 255, 255),
            1,
        )

    out_dir = Path(settings.RESULTS_DIR) / inspection_id
    out_dir.mkdir(parents=True, exist_ok=True)

    mask_path = out_dir / "mask.png"
    heatmap_path = out_dir / "heatmap.png"
    overlay_path = out_dir / "overlay.png"

    cv2.imwrite(str(mask_path), mask_255)
    cv2.imwrite(str(heatmap_path), heatmap_bgr)
    cv2.imwrite(str(overlay_path), overlay)

    return ProcessedDefectOutputs(
        mask_path=mask_path,
        heatmap_path=heatmap_path,
        overlay_path=overlay_path,
        defect_area_px=defect_area_px,
        defect_area_pct=defect_area_pct,
        region_count=len(bounding_boxes),
        bounding_boxes=bounding_boxes,
    )
