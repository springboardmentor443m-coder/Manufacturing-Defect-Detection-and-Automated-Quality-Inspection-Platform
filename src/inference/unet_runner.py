"""VisionInspect AI — Supervised U-Net Segmentation Runtime Runner.

Consumes verified category manifests from Phase 5A ModelRegistry and delegates
checkpoint deserialization and threshold cross-checking strictly to
`UNetSegmentor.from_checkpoint`.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np
import torch
from PIL import Image

from src.inference.base import (
    ArtifactVerificationError,
    BaseModelRunner,
    InvalidOutputShapeError,
    ModelExecutionError,
    ModelInitializationError,
    NonFiniteOutputError,
    PreparedInferenceInput,
    RunnerPrediction,
    UNetRawOutput,
    prepare_inference_input,
    resolve_inference_device,
    validate_approved_category,
)
from src.inference.registry import ModelRegistry, RegistryError
from src.models.unet.inference import UNetPredictionResult, UNetSegmentor
from src.preprocessing.preprocessor import ImagePreprocessConfig, ImagePreprocessor

logger = logging.getLogger(__name__)


class UNetRunner(BaseModelRunner):
    """Category-isolated U-Net runner using calibrated validation thresholds.

    Thread-safety:
        An internal `threading.RLock` protects lazy segmentor initialization and
        category cache lookups. Segmentor forward passes execute in `eval()` mode under
        `torch.inference_mode()`.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        device: Union[str, torch.device] = "cpu",
        preprocessor: Optional[ImagePreprocessor] = None,
    ) -> None:
        self._registry = registry
        self._device = (
            device
            if isinstance(device, torch.device)
            else resolve_inference_device(device)
        )
        self._preprocessor = preprocessor or ImagePreprocessor(
            ImagePreprocessConfig(target_size=(256, 256))
        )
        self._lock = threading.RLock()
        self._segmentors: Dict[str, UNetSegmentor] = {}
        self._artifact_sha256s: Dict[str, str] = {}

    @property
    def model_type(self) -> str:
        return "unet"

    @property
    def device(self) -> torch.device:
        return self._device

    def is_loaded(self, category: str) -> bool:
        norm_cat = validate_approved_category(category)
        with self._lock:
            return norm_cat in self._segmentors

    def unload(self, category: Optional[str] = None) -> None:
        with self._lock:
            if category is None:
                self._segmentors.clear()
                self._artifact_sha256s.clear()
            else:
                norm_cat = validate_approved_category(category)
                self._segmentors.pop(norm_cat, None)
                self._artifact_sha256s.pop(norm_cat, None)

    def load(self, category: str) -> None:
        norm_cat = validate_approved_category(category)
        with self._lock:
            if norm_cat in self._segmentors:
                return

            try:
                verification = self._registry.verify_category(norm_cat)
                manifest = self._registry.get_artifact_manifest(norm_cat)
            except RegistryError as exc:
                raise ArtifactVerificationError(
                    f"Registry verification failed for U-Net '{norm_cat}': {exc}"
                ) from exc

            unet_manifest = manifest.unet
            try:
                segmentor = UNetSegmentor.from_checkpoint(
                    unet_manifest.checkpoint_path,
                    expected_category=norm_cat,
                    validation_metrics_path=unet_manifest.validation_metrics_path,
                    threshold_sweep_path=unet_manifest.threshold_sweep_path,
                    device=self._device,
                    preprocessor=self._preprocessor,
                )
            except Exception as exc:
                raise ModelInitializationError(
                    f"Failed to initialize UNetSegmentor for '{norm_cat}': {exc}"
                ) from exc

            if abs(segmentor.threshold - verification.unet_threshold) > 1e-9:
                raise ArtifactVerificationError(
                    f"Loaded UNetSegmentor threshold ({segmentor.threshold}) differs from "
                    f"verified calibration threshold ({verification.unet_threshold}) for '{norm_cat}'."
                )

            self._segmentors[norm_cat] = segmentor
            self._artifact_sha256s[norm_cat] = verification.unet_sha256

    def predict(
        self,
        image: Union[Path, str, bytes, Image.Image, torch.Tensor, PreparedInferenceInput],
        category: str,
    ) -> RunnerPrediction:
        norm_cat = validate_approved_category(category)
        with self._lock:
            self.load(norm_cat)
            segmentor = self._segmentors[norm_cat]
            sha256 = self._artifact_sha256s[norm_cat]
            manifest = self._registry.get_artifact_manifest(norm_cat)

        expected_wh = (
            manifest.preprocessing.input_width,
            manifest.preprocessing.input_height,
        )
        prepared = prepare_inference_input(
            image,
            preprocessor=self._preprocessor,
            expected_size=expected_wh,
        )

        t_start = time.perf_counter()
        try:
            with torch.inference_mode():
                pred: UNetPredictionResult = segmentor.predict(
                    prepared.tensor,
                    category=norm_cat,
                )
        except Exception as exc:
            raise ModelExecutionError(
                f"U-Net inference execution failed for '{norm_cat}': {exc}"
            ) from exc
        duration_ms = (time.perf_counter() - t_start) * 1000.0

        if pred.category != norm_cat:
            raise ModelExecutionError(
                f"U-Net output category mismatch: expected '{norm_cat}', got '{pred.category}'."
            )

        prob_2d = (
            pred.probability_map.detach()
            .to(dtype=torch.float32, device="cpu")
            .numpy()
            .copy()
        )
        mask_2d = (
            pred.binary_mask.detach()
            .to(dtype=torch.uint8, device="cpu")
            .numpy()
            .copy()
        )

        expected_hw = (prepared.processed_height, prepared.processed_width)
        if prob_2d.shape != expected_hw or mask_2d.shape != expected_hw:
            raise InvalidOutputShapeError(
                f"U-Net output shapes prob={prob_2d.shape}, mask={mask_2d.shape} mismatch expected {expected_hw}."
            )
        if not bool(np.isfinite(prob_2d).all()):
            raise NonFiniteOutputError(
                f"U-Net probability_map contains non-finite values for '{norm_cat}'."
            )
        if float(prob_2d.min()) < 0.0 or float(prob_2d.max()) > 1.0:
            raise NonFiniteOutputError(
                f"U-Net probability_map out of [0, 1] bounds: [{prob_2d.min()}, {prob_2d.max()}]."
            )
        if not bool(np.isin(mask_2d, (0, 1)).all()):
            raise InvalidOutputShapeError(
                f"U-Net binary_mask contains non-binary values for '{norm_cat}'."
            )
        if not (math.isfinite(pred.max_probability) and math.isfinite(pred.mean_probability)):
            raise NonFiniteOutputError(
                f"U-Net probability summary metrics are non-finite for '{norm_cat}'."
            )

        prob_2d.setflags(write=False)
        mask_2d.setflags(write=False)

        raw_out = UNetRawOutput(
            category=norm_cat,
            score_space=manifest.unet.score_space,
            probability_map=prob_2d,
            binary_mask=mask_2d,
            calibrated_threshold=float(pred.threshold),
            threshold_source=str(pred.threshold_source or "calibrated"),
            predicted_defect_pixels=int(pred.predicted_defect_pixels),
            predicted_defect_area_pct=float(pred.predicted_defect_area_pct),
            max_probability=float(pred.max_probability),
            mean_probability=float(pred.mean_probability),
            checkpoint_sha256=sha256,
        )

        return RunnerPrediction(
            category=norm_cat,
            model_type=self.model_type,
            artifact_sha256=sha256,
            protocol=None,
            inference_duration_ms=float(duration_ms),
            input_width=prepared.original_width,
            input_height=prepared.original_height,
            processed_width=prepared.processed_width,
            processed_height=prepared.processed_height,
            device=str(self._device),
            success=True,
            patchcore_output=None,
            unet_output=raw_out,
        )
