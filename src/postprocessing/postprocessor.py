"""VisionInspect AI — Conservative OpenCV Post-Processing & Heatmap Display Engine.

Extracts pixel-level defect evidence strictly from calibrated U-Net binary masks while
preserving the original raw mask untouched. Prepares display-only PatchCore anomaly
heatmaps without falsely interpreting distances as calibrated probabilities or masks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Tuple

import cv2
import numpy as np

from src.postprocessing.geometry import (
    COORDINATE_CONVENTION,
    DefectComponent,
    PostProcessingError,
    extract_connected_components,
    validate_and_normalize_binary_mask,
)


@dataclass(frozen=True)
class MaskPostProcessConfig:
    """Explicitly configured parameters for U-Net binary mask geometry extraction."""

    apply_morphology: bool = False
    morph_operation: Literal["open", "close", "open_then_close"] = "open_then_close"
    morph_kernel_size: int = 3
    morph_kernel_shape: Literal["ellipse", "rect"] = "ellipse"
    min_component_area_px: int = 1
    connectivity: Literal[4, 8] = 8

    def __post_init__(self) -> None:
        if self.morph_kernel_size < 3 or self.morph_kernel_size % 2 == 0:
            raise PostProcessingError(
                f"morph_kernel_size must be an odd integer >= 3, got {self.morph_kernel_size}."
            )
        if self.morph_operation not in ("open", "close", "open_then_close"):
            raise PostProcessingError(
                f"Unsupported morph_operation: {self.morph_operation!r}."
            )
        if self.morph_kernel_shape not in ("ellipse", "rect"):
            raise PostProcessingError(
                f"Unsupported morph_kernel_shape: {self.morph_kernel_shape!r}."
            )
        if self.min_component_area_px < 1:
            raise PostProcessingError(
                f"min_component_area_px must be >= 1, got {self.min_component_area_px}."
            )
        if self.connectivity not in (4, 8):
            raise PostProcessingError(
                f"connectivity must be 4 or 8, got {self.connectivity}."
            )


@dataclass(frozen=True)
class MaskPostProcessResult:
    """Immutable pixel-space geometry evidence extracted from a calibrated U-Net mask."""

    raw_binary_mask: np.ndarray        # Read-only untouched calibrated mask in {0, 1}
    processed_binary_mask: np.ndarray  # Read-only mask used for connected components
    morphology_applied: bool
    coordinate_convention: str
    coordinate_space: str
    image_width: int
    image_height: int
    processed_width: int
    processed_height: int
    defect_count: int
    total_defect_pixels: int
    total_defect_area_pct: float
    components: Tuple[DefectComponent, ...]


@dataclass(frozen=True)
class PatchCoreDisplayHeatmap:
    """Display-normalized PatchCore heatmap container (explicitly non-probabilistic)."""

    raw_anomaly_map: np.ndarray        # Read-only raw Euclidean k-NN map (processed size)
    display_map_01: np.ndarray         # Read-only [0, 1] min-max scaled display array
    raw_min: float
    raw_max: float
    gaussian_kernel_size: Optional[int]
    output_width: int
    output_height: int
    visualization_only: bool = True
    is_calibrated_probability: bool = False


class DefectPostProcessor:
    """Conservative OpenCV post-processor keeping U-Net geometry & PatchCore display separate."""

    def __init__(self, config: Optional[MaskPostProcessConfig] = None) -> None:
        self._config = config or MaskPostProcessConfig()

    @property
    def config(self) -> MaskPostProcessConfig:
        return self._config

    def _apply_morphology(self, mask_01: np.ndarray) -> np.ndarray:
        shape_flag = (
            cv2.MORPH_ELLIPSE
            if self._config.morph_kernel_shape == "ellipse"
            else cv2.MORPH_RECT
        )
        k = self._config.morph_kernel_size
        kernel = cv2.getStructuringElement(shape_flag, (k, k))

        work = mask_01.copy()
        if self._config.morph_operation in ("open", "open_then_close"):
            work = cv2.morphologyEx(work, cv2.MORPH_OPEN, kernel)
        if self._config.morph_operation in ("close", "open_then_close"):
            work = cv2.morphologyEx(work, cv2.MORPH_CLOSE, kernel)
        return (work > 0).astype(np.uint8)

    def process_unet_mask(
        self,
        binary_mask: np.ndarray,
        *,
        original_size: Optional[Tuple[int, int]] = None,
    ) -> MaskPostProcessResult:
        """Validates raw U-Net binary mask, optionally denoises copy, and extracts geometry."""
        raw_mask = validate_and_normalize_binary_mask(binary_mask)
        proc_h, proc_w = raw_mask.shape

        if self._config.apply_morphology:
            processed_mask = self._apply_morphology(raw_mask)
            morph_applied = True
        else:
            processed_mask = raw_mask.copy()
            morph_applied = False

        components = extract_connected_components(
            processed_mask,
            min_component_area_px=self._config.min_component_area_px,
            connectivity=self._config.connectivity,
            original_size=original_size,
        )

        # Total defect area over valid retained components (on processed grid)
        total_px = sum(c.pixel_area for c in components)
        total_grid = proc_h * proc_w
        area_pct = (float(total_px) / float(total_grid)) * 100.0 if total_grid > 0 else 0.0

        raw_ro = raw_mask.copy()
        raw_ro.setflags(write=False)
        proc_ro = processed_mask.copy()
        proc_ro.setflags(write=False)

        img_w, img_h = (
            (int(original_size[0]), int(original_size[1]))
            if original_size is not None
            else (proc_w, proc_h)
        )
        coord_space = "original" if original_size is not None else "processed"

        return MaskPostProcessResult(
            raw_binary_mask=raw_ro,
            processed_binary_mask=proc_ro,
            morphology_applied=morph_applied,
            coordinate_convention=COORDINATE_CONVENTION,
            coordinate_space=coord_space,
            image_width=img_w,
            image_height=img_h,
            processed_width=proc_w,
            processed_height=proc_h,
            defect_count=len(components),
            total_defect_pixels=int(total_px),
            total_defect_area_pct=float(area_pct),
            components=components,
        )


def prepare_patchcore_display_heatmap(
    anomaly_map: np.ndarray,
    *,
    output_size: Optional[Tuple[int, int]] = None,
    gaussian_kernel_size: Optional[int] = None,
) -> PatchCoreDisplayHeatmap:
    """Prepares a min-max scaled display heatmap from raw PatchCore k-NN distances."""
    if not isinstance(anomaly_map, np.ndarray) or anomaly_map.ndim != 2:
        raise PostProcessingError(
            "PatchCore anomaly_map must be a 2D NumPy ndarray (H, W)."
        )
    if anomaly_map.shape[0] <= 0 or anomaly_map.shape[1] <= 0:
        raise PostProcessingError(
            f"PatchCore anomaly_map cannot be empty, got shape {anomaly_map.shape}."
        )
    if not bool(np.isfinite(anomaly_map).all()):
        raise PostProcessingError("PatchCore anomaly_map contains NaN or Inf values.")

    raw_ro = anomaly_map.astype(np.float32, copy=True)
    raw_min = float(raw_ro.min())
    raw_max = float(raw_ro.max())

    work = raw_ro.copy()
    if output_size is not None:
        out_w, out_h = int(output_size[0]), int(output_size[1])
        if out_w <= 0 or out_h <= 0:
            raise PostProcessingError(f"output_size must be positive, got {output_size}.")
        if (work.shape[1], work.shape[0]) != (out_w, out_h):
            work = cv2.resize(work, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    else:
        out_h, out_w = work.shape

    if gaussian_kernel_size is not None:
        k = int(gaussian_kernel_size)
        if k < 3 or k % 2 == 0:
            raise PostProcessingError(
                f"gaussian_kernel_size must be an odd integer >= 3, got {k}."
            )
        work = cv2.GaussianBlur(work, (k, k), sigmaX=0)

    w_min = float(work.min())
    w_max = float(work.max())
    if (w_max - w_min) > 1e-12:
        display_01 = ((work - w_min) / (w_max - w_min)).astype(np.float32)
        display_01 = np.clip(display_01, 0.0, 1.0)
    else:
        display_01 = np.zeros_like(work, dtype=np.float32)

    raw_ro.setflags(write=False)
    display_01.setflags(write=False)

    return PatchCoreDisplayHeatmap(
        raw_anomaly_map=raw_ro,
        display_map_01=display_01,
        raw_min=raw_min,
        raw_max=raw_max,
        gaussian_kernel_size=int(gaussian_kernel_size) if gaussian_kernel_size is not None else None,
        output_width=out_w,
        output_height=out_h,
        visualization_only=True,
        is_calibrated_probability=False,
    )
