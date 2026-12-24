"""Focused validation tests for Phase 5B unified InferenceDispatcher."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
from PIL import Image

from src.core.config import Settings
from src.inference.base import (
    ModelExecutionError,
    PatchCoreRawOutput,
    RunnerPrediction,
    UNetRawOutput,
    UnsupportedCategoryError,
    UnsupportedModelTypeError,
)
from src.inference.dispatcher import InferenceDispatcher
from src.inference.registry import ModelRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent


def _png_bytes(w: int = 300, h: int = 240) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (100, 140, 180)).save(buf, format="PNG")
    return buf.getvalue()


class _StubRunner:
    def __init__(self, model_type: str, *, fail: bool = False) -> None:
        self._model_type = model_type
        self._fail = fail
        self.load_calls: Dict[str, int] = {}
        self.predict_calls: int = 0
        self._loaded: set[str] = set()

    def is_loaded(self, category: str) -> bool:
        return category in self._loaded

    def load(self, category: str) -> None:
        self.load_calls[category] = self.load_calls.get(category, 0) + 1
        self._loaded.add(category)

    def unload(self, category: str | None = None) -> None:
        if category is None:
            self._loaded.clear()
        else:
            self._loaded.discard(category)

    def predict(self, prepared, category: str) -> RunnerPrediction:
        self.load(category)
        self.predict_calls += 1
        if self._fail:
            raise ModelExecutionError(f"{self._model_type} synthetic failure for {category}")

        if self._model_type == "patchcore":
            return RunnerPrediction(
                category=category,
                model_type="patchcore",
                artifact_sha256="1" * 64,
                protocol="protocol_b",
                inference_duration_ms=4.2,
                input_width=prepared.original_width,
                input_height=prepared.original_height,
                processed_width=prepared.processed_width,
                processed_height=prepared.processed_height,
                device="cpu",
                success=True,
                patchcore_output=PatchCoreRawOutput(
                    category=category,
                    protocol="protocol_b",
                    score_space="unbounded_euclidean_knn_distance",
                    anomaly_score=4.75,
                    calibrated_threshold=3.8991,
                    is_anomaly=True,
                    confidence_margin=0.8509,
                    anomaly_map=np.full((256, 256), 4.75, dtype=np.float32),
                    calibration_protocol="protocol_b_supervised_unet",
                    artifact_sha256="1" * 64,
                ),
            )
        return RunnerPrediction(
            category=category,
            model_type="unet",
            artifact_sha256="2" * 64,
            protocol=None,
            inference_duration_ms=7.8,
            input_width=prepared.original_width,
            input_height=prepared.original_height,
            processed_width=prepared.processed_width,
            processed_height=prepared.processed_height,
            device="cpu",
            success=True,
            unet_output=UNetRawOutput(
                category=category,
                score_space="sigmoid_pixel_probability",
                probability_map=np.full((256, 256), 0.72, dtype=np.float32),
                binary_mask=np.ones((256, 256), dtype=np.uint8),
                calibrated_threshold=0.60,
                threshold_source="calibrated",
                predicted_defect_pixels=65536,
                predicted_defect_area_pct=100.0,
                max_probability=0.72,
                mean_probability=0.72,
                checkpoint_sha256="2" * 64,
            ),
        )


def test_dispatcher_modes_isolation_and_no_score_averaging() -> None:
    reg = ModelRegistry.from_settings(Settings(), project_root=REPO_ROOT)
    pc = _StubRunner("patchcore")
    un = _StubRunner("unet")
    disp = InferenceDispatcher(reg, patchcore_runner=pc, unet_runner=un)  # type: ignore[arg-type]

    # Lazy initialization: nothing loaded at construction
    assert disp.loaded_models() == {"patchcore": (), "unet": ()}

    # PatchCore-only
    res_pc = disp.dispatch(_png_bytes(), "bottle", mode="patchcore")
    assert res_pc.status == "COMPLETED" and res_pc.success is True
    assert res_pc.patchcore_prediction is not None and res_pc.unet_prediction is None
    assert pc.predict_calls == 1 and un.predict_calls == 0

    # U-Net-only
    res_un = disp.dispatch(_png_bytes(), "metal_nut", mode="unet")
    assert res_un.unet_prediction is not None and res_un.patchcore_prediction is None
    assert un.predict_calls == 1 and pc.predict_calls == 1

    # Dual mode: independent raw score spaces preserved, no combined score or QC disposition
    res_dual = disp.dispatch(_png_bytes(400, 300), "tile", mode="dual")
    assert res_dual.status == "COMPLETED"
    assert res_dual.partial_failure is False
    assert res_dual.patchcore_prediction is not None and res_dual.unet_prediction is not None
    assert res_dual.patchcore_prediction.patchcore_output is not None
    assert res_dual.unet_prediction.unet_output is not None
    assert res_dual.patchcore_prediction.patchcore_output.score_space == "unbounded_euclidean_knn_distance"
    assert res_dual.unet_prediction.unet_output.score_space == "sigmoid_pixel_probability"
    assert res_dual.patchcore_duration_ms == pytest.approx(4.2)
    assert res_dual.unet_duration_ms == pytest.approx(7.8)
    assert not hasattr(res_dual, "combined_score")
    assert not hasattr(res_dual, "qc_disposition")

    # Warmup & cache clear
    warm = disp.warmup(["bottle", "tile"], mode="dual")
    assert set(warm["patchcore"]) == {"bottle", "tile"}
    disp.clear_cache("bottle")
    assert "bottle" not in disp.loaded_models()["patchcore"]


def test_dispatcher_validation_and_partial_failure_policy() -> None:
    reg = ModelRegistry.from_settings(Settings(), project_root=REPO_ROOT)

    # Partial failure (PatchCore fails, U-Net succeeds)
    disp_partial = InferenceDispatcher(
        reg,
        patchcore_runner=_StubRunner("patchcore", fail=True),  # type: ignore[arg-type]
        unet_runner=_StubRunner("unet", fail=False),  # type: ignore[arg-type]
    )
    res_deg = disp_partial.dispatch(_png_bytes(), "bottle", mode="dual", allow_partial_failure=True)
    assert res_deg.status == "PARTIAL_FAILURE"
    assert res_deg.success is False
    assert res_deg.partial_failure is True
    assert res_deg.patchcore_prediction is None
    assert res_deg.unet_prediction is not None
    assert "patchcore" in res_deg.errors

    # Fail-fast raises immediately on partial failure
    with pytest.raises(ModelExecutionError):
        disp_partial.dispatch(_png_bytes(), "bottle", mode="dual", allow_partial_failure=False)

    # Both fail raises ModelExecutionError
    disp_both_fail = InferenceDispatcher(
        reg,
        patchcore_runner=_StubRunner("patchcore", fail=True),  # type: ignore[arg-type]
        unet_runner=_StubRunner("unet", fail=True),  # type: ignore[arg-type]
    )
    with pytest.raises(ModelExecutionError):
        disp_both_fail.dispatch(_png_bytes(), "bottle", mode="dual", allow_partial_failure=True)

    # Unsupported category & dispatch mode rejected
    with pytest.raises(UnsupportedCategoryError):
        disp_partial.dispatch(_png_bytes(), "gear", mode="dual")
    with pytest.raises(UnsupportedModelTypeError):
        disp_partial.dispatch(_png_bytes(), "bottle", mode="ensemble_avg")
