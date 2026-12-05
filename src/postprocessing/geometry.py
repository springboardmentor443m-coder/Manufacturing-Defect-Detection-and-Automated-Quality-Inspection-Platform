"""VisionInspect AI — OpenCV Connected-Component Geometry Extraction.

Extracts deterministic pixel-space bounding boxes, centroids, and pixel areas
strictly from calibrated U-Net binary segmentation masks. Never assigns defect
subtype labels, severity tiers, or uncalibrated physical units.

Coordinate Convention:
    `COORDINATE_CONVENTION = "half_open_[xmin,ymin,xmax,ymax)"`
    Top-left origin `(0, 0)` with `x` horizontal and `y` vertical. Bounding boxes
    satisfy `0 <= xmin < xmax <= width` and `0 <= ymin < ymax <= height`, where
    `width_px = xmax - xmin` and `height_px = ymax - ymin`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

COORDINATE_CONVENTION: str = "half_open_[xmin,ymin,xmax,ymax)"


class PostProcessingError(Exception):
    """Base exception for OpenCV post-processing and geometry errors."""


class InvalidMaskError(PostProcessingError, ValueError):
    """Raised when an input binary mask fails rank, dtype, finiteness, or {0,1}/{0,255} checks."""


@dataclass(frozen=True)
class DefectComponent:
    """Pixel-space geometry descriptor for a single connected foreground region."""

    component_id: int
    bbox: Tuple[int, int, int, int]            # [xmin, ymin, xmax, ymax) in target coordinate_space
    centroid: Tuple[float, float]              # (cx, cy) in target coordinate_space
    processed_bbox: Tuple[int, int, int, int]  # [xmin, ymin, xmax, ymax) in mask pixel grid
    processed_centroid: Tuple[float, float]    # (cx, cy) in mask pixel grid
    pixel_area: int                            # Exact foreground pixel count in mask grid
    area_ratio_pct: float                      # Percentage of processed mask area
    coordinate_space: str                      # "original" or "processed"
    coordinate_convention: str = COORDINATE_CONVENTION


def validate_and_normalize_binary_mask(mask: np.ndarray) -> np.ndarray:
    """Validates a 2D binary mask and returns a fresh uint8 array containing strictly {0, 1}."""
    if not isinstance(mask, np.ndarray):
        raise InvalidMaskError(f"Expected NumPy ndarray mask, got {type(mask).__name__}.")
    if mask.ndim != 2 or mask.shape[0] <= 0 or mask.shape[1] <= 0:
        raise InvalidMaskError(
            f"Binary mask must be non-empty 2D (H, W), got shape {mask.shape}."
        )
    if np.issubdtype(mask.dtype, np.floating) and not bool(np.isfinite(mask).all()):
        raise InvalidMaskError("Binary mask contains NaN or Inf values.")

    if mask.dtype == np.bool_:
        return mask.astype(np.uint8, copy=True)

    unique_vals = set(np.unique(mask).tolist())
    if unique_vals.issubset({0, 1}):
        return mask.astype(np.uint8, copy=True)
    if unique_vals.issubset({0, 255}):
        return (mask == 255).astype(np.uint8)

    raise InvalidMaskError(
        f"Mask values must belong strictly to {{0, 1}} or {{0, 255}}; found {sorted(unique_vals)[:8]}."
    )


def extract_connected_components(
    binary_mask_01: np.ndarray,
    *,
    min_component_area_px: int = 1,
    connectivity: int = 8,
    original_size: Optional[Tuple[int, int]] = None,
) -> Tuple[DefectComponent, ...]:
    """Extracts and deterministically orders connected defect regions from a {0,1} mask."""
    if min_component_area_px < 1:
        raise InvalidMaskError(
            f"min_component_area_px must be >= 1, got {min_component_area_px}."
        )
    if connectivity not in (4, 8):
        raise InvalidMaskError(f"connectivity must be 4 or 8, got {connectivity}.")

    mask_u8 = validate_and_normalize_binary_mask(binary_mask_01)
    proc_h, proc_w = mask_u8.shape
    total_pixels = proc_h * proc_w

    if original_size is not None:
        orig_w, orig_h = int(original_size[0]), int(original_size[1])
        if orig_w <= 0 or orig_h <= 0:
            raise InvalidMaskError(f"original_size must be positive, got {original_size}.")
        scale_x = float(orig_w) / float(proc_w)
        scale_y = float(orig_h) / float(proc_h)
        coord_space = "original"
    else:
        orig_w, orig_h = proc_w, proc_h
        scale_x = 1.0
        scale_y = 1.0
        coord_space = "processed"

    num_labels, _labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask_u8,
        connectivity=connectivity,
    )

    raw_items: List[DefectComponent] = []
    for label_idx in range(1, num_labels):
        px_area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if px_area < min_component_area_px:
            continue

        px_x = int(stats[label_idx, cv2.CC_STAT_LEFT])
        px_y = int(stats[label_idx, cv2.CC_STAT_TOP])
        px_w = int(stats[label_idx, cv2.CC_STAT_WIDTH])
        px_h = int(stats[label_idx, cv2.CC_STAT_HEIGHT])

        px_xmin = max(0, min(px_x, proc_w - 1))
        px_ymin = max(0, min(px_y, proc_h - 1))
        px_xmax = max(px_xmin + 1, min(px_x + px_w, proc_w))
        px_ymax = max(px_ymin + 1, min(px_y + px_h, proc_h))

        proc_cx = float(centroids[label_idx, 0])
        proc_cy = float(centroids[label_idx, 1])

        if coord_space == "original":
            xmin = min(max(int(math.floor(px_xmin * scale_x)), 0), orig_w - 1)
            ymin = min(max(int(math.floor(px_ymin * scale_y)), 0), orig_h - 1)
            xmax = min(max(int(math.ceil(px_xmax * scale_x)), xmin + 1), orig_w)
            ymax = min(max(int(math.ceil(px_ymax * scale_y)), ymin + 1), orig_h)
            cx = float(proc_cx * scale_x)
            cy = float(proc_cy * scale_y)
        else:
            xmin, ymin, xmax, ymax = px_xmin, px_ymin, px_xmax, px_ymax
            cx, cy = proc_cx, proc_cy

        area_pct = (float(px_area) / float(total_pixels)) * 100.0 if total_pixels > 0 else 0.0
        raw_items.append(
            DefectComponent(
                component_id=-1,
                bbox=(xmin, ymin, xmax, ymax),
                centroid=(cx, cy),
                processed_bbox=(px_xmin, px_ymin, px_xmax, px_ymax),
                processed_centroid=(proc_cx, proc_cy),
                pixel_area=px_area,
                area_ratio_pct=area_pct,
                coordinate_space=coord_space,
                coordinate_convention=COORDINATE_CONVENTION,
            )
        )

    # Deterministic sort: largest area first, then top-left to bottom-right coordinates
    raw_items.sort(
        key=lambda c: (
            -c.pixel_area,
            c.processed_bbox[1],
            c.processed_bbox[0],
            c.processed_bbox[3],
            c.processed_bbox[2],
        )
    )

    return tuple(
        DefectComponent(
            component_id=idx,
            bbox=item.bbox,
            centroid=item.centroid,
            processed_bbox=item.processed_bbox,
            processed_centroid=item.processed_centroid,
            pixel_area=item.pixel_area,
            area_ratio_pct=item.area_ratio_pct,
            coordinate_space=item.coordinate_space,
            coordinate_convention=item.coordinate_convention,
        )
        for idx, item in enumerate(raw_items)
    )
