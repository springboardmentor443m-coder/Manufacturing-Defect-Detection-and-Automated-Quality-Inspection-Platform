"""VisionInspect AI — Deterministic OpenCV PNG Visual Evidence Generator.

Generates PNG visual evidence keeping PatchCore anomaly heatmaps (Euclidean distance
display only) strictly separated from U-Net sigmoid probability maps, binary masks,
and bounding-box overlays. Never embeds PASS/REJECT dispositions, severity tiers, or
defect subtype names.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from src.postprocessing.geometry import PostProcessingError, validate_and_normalize_binary_mask
from src.postprocessing.postprocessor import MaskPostProcessResult, PatchCoreDisplayHeatmap


class VisualizationError(PostProcessingError):
    """Raised when image validation, color conversion, blending, or PNG encoding fails."""


@dataclass(frozen=True)
class VisualEvidenceBundle:
    """Deterministic PNG visual evidence bytes for an inspection pass."""

    width: int
    height: int
    original_rgb_png: bytes
    composite_inspection_png: bytes
    patchcore_heatmap_png: Optional[bytes] = None
    unet_probability_png: Optional[bytes] = None
    unet_binary_mask_png: Optional[bytes] = None
    unet_bbox_overlay_png: Optional[bytes] = None


def _validate_rgb_image(rgb_image: np.ndarray) -> np.ndarray:
    if not isinstance(rgb_image, np.ndarray):
        raise VisualizationError(f"Expected RGB ndarray, got {type(rgb_image).__name__}.")
    if rgb_image.ndim != 3 or rgb_image.shape[2] != 3 or rgb_image.shape[0] <= 0 or rgb_image.shape[1] <= 0:
        raise VisualizationError(
            f"Expected 3-channel RGB array (H, W, 3), got shape {rgb_image.shape}."
        )
    if rgb_image.dtype != np.uint8:
        raise VisualizationError(f"RGB image must have dtype uint8, got {rgb_image.dtype}.")
    return rgb_image.copy()


def _validate_alpha(alpha: float) -> float:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise VisualizationError(f"alpha must be float in [0.0, 1.0], got {alpha!r}.")
    fval = float(alpha)
    if not math.isfinite(fval) or not (0.0 <= fval <= 1.0):
        raise VisualizationError(f"alpha must be finite and in [0.0, 1.0], got {fval}.")
    return fval


def _validate_01_map(arr: np.ndarray, *, target_hw: Tuple[int, int], name: str) -> np.ndarray:
    if not isinstance(arr, np.ndarray) or arr.ndim != 2:
        raise VisualizationError(f"{name} must be a 2D array (H, W).")
    if not bool(np.isfinite(arr).all()):
        raise VisualizationError(f"{name} contains NaN or Inf values.")
    work = np.clip(arr.astype(np.float32, copy=True), 0.0, 1.0)
    target_h, target_w = target_hw
    if work.shape != (target_h, target_w):
        work = cv2.resize(work, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
    return work


def _encode_bgr_png(bgr_image: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr_image)
    if not ok:
        raise VisualizationError("OpenCV failed to encode image as PNG.")
    return buf.tobytes()


def _add_header_banner(bgr_image: np.ndarray, title: str) -> np.ndarray:
    h, w, _ = bgr_image.shape
    banner_h = min(28, max(20, h // 10))
    canvas = np.zeros((h + banner_h, w, 3), dtype=np.uint8)
    canvas[:banner_h, :] = (30, 30, 30)
    canvas[banner_h:, :] = bgr_image
    font_scale = max(0.35, min(0.55, w / 650.0))
    cv2.putText(
        canvas,
        title,
        (8, int(banner_h * 0.72)),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


class InspectionVisualizer:
    """Renders deterministic OpenCV PNG visualizations without mutating input arrays."""

    def render_original_rgb_png(self, rgb_image: np.ndarray) -> bytes:
        rgb = _validate_rgb_image(rgb_image)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        return _encode_bgr_png(bgr)

    def _build_patchcore_bgr(
        self,
        rgb_image: np.ndarray,
        patchcore_display: PatchCoreDisplayHeatmap,
        *,
        alpha: float = 0.45,
    ) -> np.ndarray:
        rgb = _validate_rgb_image(rgb_image)
        a = _validate_alpha(alpha)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w, _ = bgr.shape

        norm_01 = _validate_01_map(
            patchcore_display.display_map_01,
            target_hw=(h, w),
            name="patchcore_display.display_map_01",
        )
        u8 = np.rint(norm_01 * 255.0).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_JET)
        blended = cv2.addWeighted(bgr, 1.0 - a, heat_bgr, a, 0.0)
        return blended

    def render_patchcore_heatmap_png(
        self,
        rgb_image: np.ndarray,
        patchcore_display: PatchCoreDisplayHeatmap,
        *,
        alpha: float = 0.45,
    ) -> bytes:
        blended = self._build_patchcore_bgr(rgb_image, patchcore_display, alpha=alpha)
        return _encode_bgr_png(blended)

    def _build_unet_probability_bgr(
        self,
        rgb_image: np.ndarray,
        probability_map: np.ndarray,
        *,
        alpha: float = 0.45,
    ) -> np.ndarray:
        rgb = _validate_rgb_image(rgb_image)
        a = _validate_alpha(alpha)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w, _ = bgr.shape

        prob_01 = _validate_01_map(
            probability_map,
            target_hw=(h, w),
            name="unet_probability_map",
        )
        u8 = np.rint(prob_01 * 255.0).astype(np.uint8)
        prob_bgr = cv2.applyColorMap(u8, cv2.COLORMAP_VIRIDIS)
        return cv2.addWeighted(bgr, 1.0 - a, prob_bgr, a, 0.0)

    def render_unet_probability_png(
        self,
        rgb_image: np.ndarray,
        probability_map: np.ndarray,
        *,
        alpha: float = 0.45,
    ) -> bytes:
        blended = self._build_unet_probability_bgr(rgb_image, probability_map, alpha=alpha)
        return _encode_bgr_png(blended)

    def _build_unet_mask_bgr(
        self,
        rgb_image: np.ndarray,
        binary_mask: np.ndarray,
        *,
        alpha: float = 0.45,
    ) -> np.ndarray:
        rgb = _validate_rgb_image(rgb_image)
        a = _validate_alpha(alpha)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w, _ = bgr.shape

        mask_01 = validate_and_normalize_binary_mask(binary_mask)
        if mask_01.shape != (h, w):
            mask_01 = cv2.resize(mask_01, (w, h), interpolation=cv2.INTER_NEAREST)

        overlay = bgr.copy()
        fg = mask_01 == 1
        # Red highlight in BGR color space (0, 60, 255) strictly representing U-Net calibrated mask
        overlay[fg] = (0, 60, 255)
        return cv2.addWeighted(bgr, 1.0 - a, overlay, a, 0.0)

    def render_unet_binary_mask_png(
        self,
        rgb_image: np.ndarray,
        binary_mask: np.ndarray,
        *,
        alpha: float = 0.45,
    ) -> bytes:
        blended = self._build_unet_mask_bgr(rgb_image, binary_mask, alpha=alpha)
        return _encode_bgr_png(blended)

    def _build_unet_bbox_bgr(
        self,
        rgb_image: np.ndarray,
        postprocess_result: MaskPostProcessResult,
        *,
        alpha: float = 0.35,
    ) -> np.ndarray:
        rgb = _validate_rgb_image(rgb_image)
        a = _validate_alpha(alpha)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        h, w, _ = bgr.shape

        mask_01 = postprocess_result.processed_binary_mask
        if mask_01.shape != (h, w):
            mask_01 = cv2.resize(mask_01, (w, h), interpolation=cv2.INTER_NEAREST)

        tinted = self._build_unet_mask_bgr(rgb, mask_01, alpha=a)

        # Draw crisp contours from resized processed mask
        contours, _ = cv2.findContours(mask_01, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cv2.drawContours(tinted, contours, -1, (0, 255, 255), 1, cv2.LINE_AA)

        scale_x = float(w) / float(postprocess_result.image_width)
        scale_y = float(h) / float(postprocess_result.image_height)

        for comp in postprocess_result.components:
            xmin, ymin, xmax, ymax = comp.bbox
            sx1 = max(0, min(int(round(xmin * scale_x)), w - 1))
            sy1 = max(0, min(int(round(ymin * scale_y)), h - 1))
            # Half-open [xmin, xmax) inclusive pixel corner is xmax - 1
            sx2 = max(sx1, min(int(round(xmax * scale_x)) - 1, w - 1))
            sy2 = max(sy1, min(int(round(ymax * scale_y)) - 1, h - 1))

            cv2.rectangle(tinted, (sx1, sy1), (sx2, sy2), (0, 255, 0), 2)
            label = f"#{comp.component_id} ({comp.pixel_area}px)"
            text_y = sy1 - 6 if sy1 >= 18 else min(sy1 + 14, h - 4)
            cv2.putText(
                tinted,
                label,
                (sx1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        return tinted

    def render_unet_bbox_overlay_png(
        self,
        rgb_image: np.ndarray,
        postprocess_result: MaskPostProcessResult,
        *,
        alpha: float = 0.35,
    ) -> bytes:
        annotated = self._build_unet_bbox_bgr(rgb_image, postprocess_result, alpha=alpha)
        return _encode_bgr_png(annotated)

    def render_composite_png(
        self,
        rgb_image: np.ndarray,
        *,
        patchcore_display: Optional[PatchCoreDisplayHeatmap] = None,
        unet_probability_map: Optional[np.ndarray] = None,
        postprocess_result: Optional[MaskPostProcessResult] = None,
        alpha: float = 0.45,
        panel_size: Tuple[int, int] = (320, 320),
    ) -> bytes:
        rgb = _validate_rgb_image(rgb_image)
        pw, ph = int(panel_size[0]), int(panel_size[1])
        if pw < 64 or ph < 64:
            raise VisualizationError(f"panel_size must be >= (64, 64), got {panel_size}.")

        orig_bgr = cv2.resize(
            cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
            (pw, ph),
            interpolation=cv2.INTER_AREA,
        )

        if patchcore_display is not None:
            pc_bgr = cv2.resize(
                self._build_patchcore_bgr(rgb, patchcore_display, alpha=alpha),
                (pw, ph),
                interpolation=cv2.INTER_AREA,
            )
        else:
            pc_bgr = np.full((ph, pw, 3), 24, dtype=np.uint8)
            cv2.putText(pc_bgr, "PatchCore Not Executed", (20, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        if unet_probability_map is not None:
            prob_bgr = cv2.resize(
                self._build_unet_probability_bgr(rgb, unet_probability_map, alpha=alpha),
                (pw, ph),
                interpolation=cv2.INTER_AREA,
            )
        else:
            prob_bgr = np.full((ph, pw, 3), 24, dtype=np.uint8)
            cv2.putText(prob_bgr, "U-Net Prob Not Executed", (20, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

        if postprocess_result is not None:
            bbox_bgr = cv2.resize(
                self._build_unet_bbox_bgr(rgb, postprocess_result, alpha=min(alpha, 0.35)),
                (pw, ph),
                interpolation=cv2.INTER_AREA,
            )
        else:
            bbox_bgr = np.full((ph, pw, 3), 24, dtype=np.uint8)
            cv2.putText(bbox_bgr, "U-Net Mask/BBox Not Executed", (14, ph // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (180, 180, 180), 1)

        p1 = _add_header_banner(orig_bgr, "Original RGB Input")
        p2 = _add_header_banner(pc_bgr, "PatchCore Anomaly Map (Distance Display)")
        p3 = _add_header_banner(prob_bgr, "UNet Sigmoid Probability Map")
        p4 = _add_header_banner(bbox_bgr, "UNet Calibrated Mask + BBoxes")

        top_row = np.hstack([p1, p2])
        bottom_row = np.hstack([p3, p4])
        composite = np.vstack([top_row, bottom_row])
        return _encode_bgr_png(composite)

    def render_bundle(
        self,
        rgb_image: np.ndarray,
        *,
        patchcore_display: Optional[PatchCoreDisplayHeatmap] = None,
        unet_probability_map: Optional[np.ndarray] = None,
        postprocess_result: Optional[MaskPostProcessResult] = None,
        alpha: float = 0.45,
    ) -> VisualEvidenceBundle:
        """Generates all applicable visual PNG artifacts deterministically."""
        rgb = _validate_rgb_image(rgb_image)
        h, w, _ = rgb.shape

        orig_png = self.render_original_rgb_png(rgb)
        pc_png = (
            self.render_patchcore_heatmap_png(rgb, patchcore_display, alpha=alpha)
            if patchcore_display is not None
            else None
        )
        prob_png = (
            self.render_unet_probability_png(rgb, unet_probability_map, alpha=alpha)
            if unet_probability_map is not None
            else None
        )
        mask_png = (
            self.render_unet_binary_mask_png(
                rgb, postprocess_result.raw_binary_mask, alpha=alpha
            )
            if postprocess_result is not None
            else None
        )
        bbox_png = (
            self.render_unet_bbox_overlay_png(rgb, postprocess_result, alpha=min(alpha, 0.35))
            if postprocess_result is not None
            else None
        )
        comp_png = self.render_composite_png(
            rgb,
            patchcore_display=patchcore_display,
            unet_probability_map=unet_probability_map,
            postprocess_result=postprocess_result,
            alpha=alpha,
        )

        return VisualEvidenceBundle(
            width=w,
            height=h,
            original_rgb_png=orig_png,
            composite_inspection_png=comp_png,
            patchcore_heatmap_png=pc_png,
            unet_probability_png=prob_png,
            unet_binary_mask_png=mask_png,
            unet_bbox_overlay_png=bbox_png,
        )
