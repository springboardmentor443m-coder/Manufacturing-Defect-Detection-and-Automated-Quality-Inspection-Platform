"""Focused validation tests for Phase 5B OpenCV geometry, post-processing, and visualizer."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from src.postprocessing import (
    COORDINATE_CONVENTION,
    DefectPostProcessor,
    InspectionVisualizer,
    InvalidMaskError,
    MaskPostProcessConfig,
    PostProcessingError,
    VisualizationError,
    prepare_patchcore_display_heatmap,
)


def _decode_png_bgr(png_bytes: bytes) -> np.ndarray:
    arr = np.frombuffer(png_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    assert decoded is not None
    return decoded


def test_geometry_empty_single_multi_edge_and_scaling() -> None:
    pp = DefectPostProcessor()

    # 1. Empty mask
    empty = np.zeros((256, 256), dtype=np.uint8)
    res_empty = pp.process_unet_mask(empty)
    assert res_empty.defect_count == 0
    assert res_empty.total_defect_pixels == 0
    assert res_empty.components == ()
    assert res_empty.coordinate_convention == COORDINATE_CONVENTION

    # 2. Multiple components including edge-touching region
    mask = np.zeros((100, 100), dtype=np.uint8)
    # Smaller edge-touching block (area 4x5 = 20) at top-right edge [96, 0, 100, 5)
    mask[0:5, 96:100] = 1
    # Larger block (area 10x10 = 100) at [10, 20, 20, 30)
    mask[20:30, 10:20] = 1

    res = pp.process_unet_mask(mask)
    assert res.coordinate_space == "processed"
    assert res.defect_count == 2
    assert res.total_defect_pixels == 120
    assert res.total_defect_area_pct == pytest.approx(1.2)

    # Deterministic descending-area ordering: ID 0 is 100px, ID 1 is 20px
    c0, c1 = res.components
    assert c0.component_id == 0
    assert c0.bbox == (10, 20, 20, 30)
    assert c0.pixel_area == 100
    assert c0.centroid == pytest.approx((14.5, 24.5))

    assert c1.component_id == 1
    assert c1.bbox == (96, 0, 100, 5)
    assert c1.pixel_area == 20
    assert c1.area_ratio_pct == pytest.approx(0.2)

    # 3. Coordinate scaling to original (200x400)
    res_scaled = pp.process_unet_mask(mask, original_size=(200, 400))
    assert res_scaled.coordinate_space == "original"
    assert res_scaled.image_width == 200 and res_scaled.image_height == 400
    assert res_scaled.components[0].bbox == (20, 80, 40, 120)
    assert res_scaled.components[0].processed_bbox == (10, 20, 20, 30)
    assert res_scaled.components[0].centroid == pytest.approx((29.0, 98.0))


def test_morphology_preserves_raw_mask_and_invalid_masks_rejected() -> None:
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[10:20, 10:20] = 1  # 100 px block
    mask[2, 2] = 1          # 1 px isolated speckle

    pp_morph = DefectPostProcessor(
        MaskPostProcessConfig(
            apply_morphology=True,
            morph_operation="open",
            morph_kernel_size=3,
            morph_kernel_shape="rect",
            min_component_area_px=1,
        )
    )
    res = pp_morph.process_unet_mask(mask)
    assert res.morphology_applied is True
    assert int(res.raw_binary_mask.sum()) == 101
    assert int(res.processed_binary_mask.sum()) == 100
    assert res.defect_count == 1
    assert res.components[0].pixel_area == 100

    # Invalid masks rejected cleanly
    for bad in (
        np.zeros((3, 64, 64), dtype=np.uint8),
        np.zeros((0, 64), dtype=np.uint8),
        np.full((32, 32), float("nan"), dtype=np.float32),
        np.full((32, 32), 0.4, dtype=np.float32),
    ):
        with pytest.raises(InvalidMaskError):
            pp_morph.process_unet_mask(bad)

    with pytest.raises(PostProcessingError):
        MaskPostProcessConfig(morph_kernel_size=4)


def test_patchcore_display_heatmap_keeps_raw_and_is_not_probability() -> None:
    raw = np.linspace(2.0, 6.0, num=64 * 64, dtype=np.float32).reshape(64, 64)
    raw_copy = raw.copy()

    disp = prepare_patchcore_display_heatmap(
        raw, output_size=(128, 128), gaussian_kernel_size=5
    )
    assert np.array_equal(raw, raw_copy)
    assert disp.visualization_only is True
    assert disp.is_calibrated_probability is False
    assert disp.raw_anomaly_map.shape == (64, 64)
    assert disp.display_map_01.shape == (128, 128)
    assert float(disp.display_map_01.min()) >= 0.0 and float(disp.display_map_01.max()) <= 1.0

    # Constant heatmap must normalize safely to zeros
    const = np.full((32, 32), 3.14, dtype=np.float32)
    disp_const = prepare_patchcore_display_heatmap(const)
    assert float(disp_const.display_map_01.max()) == 0.0


def test_visualizer_png_encoding_rgb_bgr_determinism_and_no_mutation() -> None:
    rgb = np.zeros((120, 160, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255  # Pure RED in RGB
    rgb_orig = rgb.copy()

    mask = np.zeros((120, 160), dtype=np.uint8)
    mask[30:60, 40:80] = 1
    prob = np.zeros((120, 160), dtype=np.float32)
    prob[30:60, 40:80] = 0.88
    pc_map = np.full((120, 160), 4.2, dtype=np.float32)
    pc_map[30:60, 40:80] = 7.9

    pp_res = DefectPostProcessor().process_unet_mask(mask)
    pc_disp = prepare_patchcore_display_heatmap(pc_map)
    vis = InspectionVisualizer()

    # Check pure RGB->BGR->PNG round-trip
    orig_png = vis.render_original_rgb_png(rgb)
    decoded_bgr = _decode_png_bgr(orig_png)
    assert decoded_bgr.shape == (120, 160, 3)
    # Pure RGB Red (255, 0, 0) decodes to BGR (0, 0, 255)
    assert tuple(int(v) for v in decoded_bgr[0, 0]) == (0, 0, 255)

    bundle1 = vis.render_bundle(
        rgb,
        patchcore_display=pc_disp,
        unet_probability_map=prob,
        postprocess_result=pp_res,
        alpha=0.45,
    )
    bundle2 = vis.render_bundle(
        rgb,
        patchcore_display=pc_disp,
        unet_probability_map=prob,
        postprocess_result=pp_res,
        alpha=0.45,
    )

    # Zero input mutation and byte-exact determinism
    assert np.array_equal(rgb, rgb_orig)
    assert bundle1.composite_inspection_png == bundle2.composite_inspection_png
    assert bundle1.patchcore_heatmap_png == bundle2.patchcore_heatmap_png
    assert bundle1.unet_bbox_overlay_png == bundle2.unet_bbox_overlay_png

    assert bundle1.patchcore_heatmap_png is not None
    assert bundle1.unet_probability_png is not None
    assert bundle1.unet_binary_mask_png is not None
    assert bundle1.unet_bbox_overlay_png is not None

    assert _decode_png_bgr(bundle1.patchcore_heatmap_png).shape == (120, 160, 3)
    assert _decode_png_bgr(bundle1.unet_bbox_overlay_png).shape == (120, 160, 3)
    comp_bgr = _decode_png_bgr(bundle1.composite_inspection_png)
    assert comp_bgr.shape[1] == 640  # Two 320px panels side-by-side

    # Bad alpha raises VisualizationError
    with pytest.raises(VisualizationError):
        vis.render_patchcore_heatmap_png(rgb, pc_disp, alpha=1.5)
