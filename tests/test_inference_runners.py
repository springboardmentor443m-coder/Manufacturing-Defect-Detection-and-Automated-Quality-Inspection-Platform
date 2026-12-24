"""Focused validation tests for Phase 5B inference runners (`PatchCoreRunner`, `UNetRunner`)."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from src.core.config import Settings
from src.inference.base import (
    ArtifactVerificationError,
    InvalidImageInputError,
    InvalidOutputShapeError,
    ModelInitializationError,
    NonFiniteOutputError,
    PreprocessingFailedError,
    prepare_inference_input,
    resolve_inference_device,
)
from src.inference.patchcore_runner import PatchCoreRunner
from src.inference.registry import ModelRegistry
from src.inference.unet_runner import UNetRunner
from src.models.patchcore.calibration import CategoryThreshold
from src.models.patchcore.model import PatchCorePrediction

REPO_ROOT = Path(__file__).resolve().parent.parent


def _make_png_bytes(width: int = 320, height: int = 280, color: tuple[int, int, int] = (120, 80, 60)) -> bytes:
    img = Image.new("RGB", (width, height), color=color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_device_resolution_cpu_and_cuda_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    assert resolve_inference_device("cpu") == torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_inference_device("auto") == torch.device("cpu")
    with pytest.raises(ModelInitializationError):
        resolve_inference_device("cuda")
    with pytest.raises(ModelInitializationError):
        resolve_inference_device("cuda:0")
    with pytest.raises(ModelInitializationError):
        resolve_inference_device("tpu")


def test_image_input_contract_and_error_handling() -> None:
    # Supported: PIL Image and PNG bytes normalize once to (1, 3, 256, 256)
    pil_img = Image.new("RGBA", (400, 300), (200, 100, 50, 255))
    prep = prepare_inference_input(pil_img)
    assert prep.tensor.shape == (1, 3, 256, 256)
    assert prep.original_width == 400
    assert prep.original_height == 300
    assert prep.processed_width == 256
    assert prep.processed_height == 256
    assert prep.original_rgb is not None and prep.original_rgb.shape == (300, 400, 3)
    assert torch.isfinite(prep.tensor).all()

    prep_bytes = prepare_inference_input(_make_png_bytes(256, 256))
    assert prep_bytes.tensor.shape == (1, 3, 256, 256)

    # Unsupported / malformed inputs
    with pytest.raises(InvalidImageInputError):
        prepare_inference_input(12345)  # type: ignore[arg-type]
    with pytest.raises(InvalidImageInputError):
        prepare_inference_input(torch.zeros((2, 3, 256, 256), dtype=torch.float32))
    with pytest.raises(InvalidImageInputError):
        prepare_inference_input(torch.zeros((1, 4, 256, 256), dtype=torch.float32))
    with pytest.raises(InvalidImageInputError):
        prepare_inference_input(torch.zeros((1, 3, 128, 128), dtype=torch.float32))
    with pytest.raises(InvalidImageInputError):
        bad_t = torch.zeros((1, 3, 256, 256), dtype=torch.float32)
        bad_t[0, 0, 0, 0] = float("nan")
        prepare_inference_input(bad_t)
    with pytest.raises(PreprocessingFailedError):
        prepare_inference_input(b"not-a-valid-image")


def test_patchcore_and_unet_runners_synthetic_integrity_and_nograd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reg = ModelRegistry.from_settings(Settings(), project_root=REPO_ROOT)

    # Verification before loading: tampering with expected sha fails before torch.load
    bad_runner_pc = PatchCoreRunner(reg)
    bad_runner_un = UNetRunner(reg)
    orig_verify = reg.verify_category

    def _fail_verify(cat: str):
        raise ArtifactVerificationError("tampered-sha256")

    monkeypatch.setattr(reg, "verify_category", _fail_verify)
    with pytest.raises(ArtifactVerificationError):
        bad_runner_pc.load("bottle")
    with pytest.raises(ArtifactVerificationError):
        bad_runner_un.load("bottle")
    monkeypatch.setattr(reg, "verify_category", orig_verify)

    # Mocked PatchCoreModel + Calibration to test no-grad, shape & non-finite guards
    grad_states = []

    class _FakePCModel:
        device = torch.device("cpu")

        def predict(self, x: torch.Tensor) -> PatchCorePrediction:
            grad_states.append(torch.is_grad_enabled())
            return PatchCorePrediction(
                category="bottle",
                image_scores=torch.tensor([4.5], dtype=torch.float32),
                anomaly_map=torch.full((1, 1, 256, 256), 4.5, dtype=torch.float32),
                patch_scores=torch.ones((1, 1024), dtype=torch.float32),
            )

    runner_pc = PatchCoreRunner(reg)
    runner_pc._models["bottle"] = _FakePCModel()  # type: ignore[assignment]
    runner_pc._policies["bottle"] = SimpleNamespace(  # type: ignore[assignment]
        evaluate=lambda c, s: SimpleNamespace(threshold=3.8991, is_anomaly=True, confidence_margin=s - 3.8991)
    )
    runner_pc._calibration_protocols["bottle"] = "protocol_b_supervised_unet"
    runner_pc._artifact_sha256s["bottle"] = "a" * 64

    res_pc = runner_pc.predict(_make_png_bytes(320, 240), "bottle")
    assert grad_states == [False]
    assert res_pc.model_type == "patchcore"
    assert res_pc.protocol == "protocol_b"
    assert res_pc.input_width == 320 and res_pc.input_height == 240
    assert res_pc.patchcore_output is not None
    assert res_pc.patchcore_output.score_space == "unbounded_euclidean_knn_distance"
    assert res_pc.patchcore_output.anomaly_map.shape == (256, 256)
    assert np.isfinite(res_pc.patchcore_output.anomaly_map).all()

    # Non-finite PatchCore output rejected
    class _NaNPCModel:
        device = torch.device("cpu")

        def predict(self, x: torch.Tensor) -> PatchCorePrediction:
            return PatchCorePrediction(
                category="bottle",
                image_scores=torch.tensor([float("nan")]),
                anomaly_map=torch.zeros((1, 1, 256, 256)),
                patch_scores=torch.zeros((1, 1024)),
            )

    runner_pc._models["bottle"] = _NaNPCModel()  # type: ignore[assignment]
    with pytest.raises(NonFiniteOutputError):
        runner_pc.predict(_make_png_bytes(), "bottle")

    # Bad U-Net output shape rejected
    class _BadShapeUNet:
        def predict(self, x: torch.Tensor, category: str):
            return SimpleNamespace(
                category=category,
                probability_map=torch.zeros((128, 128), dtype=torch.float32),
                binary_mask=torch.zeros((128, 128), dtype=torch.float32),
                threshold=0.60,
                threshold_source="calibrated",
                predicted_defect_pixels=0,
                predicted_defect_area_pct=0.0,
                max_probability=0.0,
                mean_probability=0.0,
            )

    runner_un = UNetRunner(reg)
    runner_un._segmentors["bottle"] = _BadShapeUNet()  # type: ignore[assignment]
    runner_un._artifact_sha256s["bottle"] = "b" * 64
    with pytest.raises(InvalidOutputShapeError):
        runner_un.predict(_make_png_bytes(), "bottle")


def test_real_protocol_b_patchcore_and_unet_smoke_on_validation_image() -> None:
    """Safely verifies real Protocol B PatchCore + U-Net inference on one approved val image."""
    val_manifest_path = REPO_ROOT / "data" / "splits" / "protocol_b_supervised_unet" / "val_manifest.json"
    dataset_root = REPO_ROOT / "data" / "raw" / "mvtec_ad"
    if not val_manifest_path.is_file() or not dataset_root.is_dir():
        pytest.skip("Validation dataset not present on disk for optional real smoke test.")

    val_data = json.loads(val_manifest_path.read_text(encoding="utf-8"))
    bottle_val_rec = next(r for r in val_data["records"] if r["category"] == "bottle")
    val_image_path = dataset_root / bottle_val_rec["image_path"]
    if not val_image_path.is_file():
        pytest.skip(f"Validation image missing: {val_image_path}")

    reg = ModelRegistry.from_settings(Settings(), project_root=REPO_ROOT)
    pc_runner = PatchCoreRunner(reg, device="cpu")
    unet_runner = UNetRunner(reg, device="cpu")

    pc_res = pc_runner.predict(val_image_path, "bottle")
    un_res = unet_runner.predict(val_image_path, "bottle")

    assert pc_res.success and pc_res.patchcore_output is not None
    assert pc_res.protocol == "protocol_b"
    assert pc_res.patchcore_output.calibrated_threshold == pytest.approx(3.8991168642044074)
    assert pc_res.patchcore_output.anomaly_map.shape == (256, 256)
    assert "patchcore_protocol_b" in reg.get_artifact_manifest("bottle").patchcore.artifact_path.as_posix()

    assert un_res.success and un_res.unet_output is not None
    assert un_res.unet_output.calibrated_threshold == pytest.approx(0.60)
    assert un_res.unet_output.probability_map.shape == (256, 256)
    assert un_res.unet_output.binary_mask.shape == (256, 256)
    assert set(np.unique(un_res.unet_output.binary_mask).tolist()).issubset({0, 1})
    assert pc_res.input_width == un_res.input_width == bottle_val_rec["image_width"]
    assert pc_res.input_height == un_res.input_height == bottle_val_rec["image_height"]
