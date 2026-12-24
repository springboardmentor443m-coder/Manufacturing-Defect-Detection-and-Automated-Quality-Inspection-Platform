"""VisionInspect AI — Unified Dual-Model Inference Dispatcher.

Routes image inputs to PatchCore (`patchcore`), U-Net (`unet`), or both (`dual`)
through a shared preprocessing contract while maintaining strict score-space separation,
lazy category-isolated model caching, and explicit partial-failure reporting.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Literal, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from src.core.config import Settings, get_settings
from src.inference.base import (
    APPROVED_CATEGORIES,
    InferenceError,
    ModelExecutionError,
    PreparedInferenceInput,
    RunnerPrediction,
    UnsupportedModelTypeError,
    prepare_inference_input,
    resolve_inference_device,
    validate_approved_category,
)
from src.inference.patchcore_runner import PatchCoreRunner
from src.inference.registry import ModelRegistry
from src.inference.unet_runner import UNetRunner
from src.preprocessing.preprocessor import ImagePreprocessConfig, ImagePreprocessor

logger = logging.getLogger(__name__)

SUPPORTED_DISPATCH_MODES: Tuple[str, ...] = ("patchcore", "unet", "dual")
DispatchMode = Literal["patchcore", "unet", "dual"]


def _normalize_mode(mode: str) -> str:
    if not isinstance(mode, str) or not mode.strip():
        raise UnsupportedModelTypeError(
            f"Dispatch mode must be a non-empty string in {SUPPORTED_DISPATCH_MODES}."
        )
    norm = mode.strip().lower()
    if norm not in SUPPORTED_DISPATCH_MODES:
        raise UnsupportedModelTypeError(
            f"Unsupported dispatch mode '{mode}'. Supported modes: {SUPPORTED_DISPATCH_MODES}."
        )
    return norm


@dataclass(frozen=True)
class DispatchResult:
    """Immutable unified inference dispatch container keeping model outputs isolated."""

    category: str
    mode: str
    protocol: str
    status: str                           # "COMPLETED" or "PARTIAL_FAILURE"
    success: bool
    partial_failure: bool
    device: str
    input_width: int
    input_height: int
    processed_width: int
    processed_height: int
    total_duration_ms: float
    patchcore_duration_ms: Optional[float] = None
    unet_duration_ms: Optional[float] = None
    patchcore_prediction: Optional[RunnerPrediction] = None
    unet_prediction: Optional[RunnerPrediction] = None
    errors: Dict[str, str] = field(default_factory=dict)
    original_rgb: Optional[np.ndarray] = None


class InferenceDispatcher:
    """Coordinates lazy loading, caching, and execution across PatchCore and U-Net runners.

    Thread-safety:
        A `threading.RLock` guards runner initialization and cache access. Lazy loading
        defers PyTorch weight deserialization until a category/mode is warmed or queried.
        Notice that `original_rgb` is carried optionally for downstream OpenCV rendering and
        only one tensor representation is retained per request.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        device: Union[str, torch.device] = "cpu",
        patchcore_runner: Optional[PatchCoreRunner] = None,
        unet_runner: Optional[UNetRunner] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
        backbone_checkpoint_path: Optional[Union[str, Path]] = None,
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
        self._patchcore_runner = patchcore_runner or PatchCoreRunner(
            registry,
            device=self._device,
            backbone_checkpoint_path=backbone_checkpoint_path,
            preprocessor=self._preprocessor,
        )
        self._unet_runner = unet_runner or UNetRunner(
            registry,
            device=self._device,
            preprocessor=self._preprocessor,
        )

    @classmethod
    def from_settings(
        cls,
        settings: Optional[Settings] = None,
        *,
        project_root: Optional[Union[str, Path]] = None,
        protocol: Optional[str] = None,
        backbone_checkpoint_path: Optional[Union[str, Path]] = None,
    ) -> InferenceDispatcher:
        """Creates an uninitialized (lazy) dispatcher wired to verified ModelRegistry."""
        cfg = settings if settings is not None else get_settings()
        registry = ModelRegistry.from_settings(
            cfg,
            project_root=project_root,
            protocol=protocol,
        )
        return cls(
            registry=registry,
            device=cfg.ML_DEVICE,
            backbone_checkpoint_path=backbone_checkpoint_path,
        )

    @property
    def registry(self) -> ModelRegistry:
        return self._registry

    @property
    def device(self) -> torch.device:
        return self._device

    def loaded_models(self) -> Dict[str, Tuple[str, ...]]:
        """Reports which categories are currently loaded per model family."""
        with self._lock:
            return {
                "patchcore": tuple(
                    c for c in APPROVED_CATEGORIES if self._patchcore_runner.is_loaded(c)
                ),
                "unet": tuple(
                    c for c in APPROVED_CATEGORIES if self._unet_runner.is_loaded(c)
                ),
            }

    def warmup(
        self,
        categories: Optional[Iterable[str]] = None,
        *,
        mode: str = "dual",
    ) -> Dict[str, Tuple[str, ...]]:
        """Explicitly loads specified categories and model runners prior to traffic."""
        norm_mode = _normalize_mode(mode)
        cats = (
            tuple(validate_approved_category(c) for c in categories)
            if categories is not None
            else APPROVED_CATEGORIES
        )
        with self._lock:
            for cat in cats:
                if norm_mode in ("patchcore", "dual"):
                    self._patchcore_runner.load(cat)
                if norm_mode in ("unet", "dual"):
                    self._unet_runner.load(cat)
        return self.loaded_models()

    def clear_cache(self, category: Optional[str] = None) -> None:
        """Releases cached category weights from memory."""
        with self._lock:
            self._patchcore_runner.unload(category)
            self._unet_runner.unload(category)

    def dispatch(
        self,
        image: Union[Path, str, bytes, Image.Image, torch.Tensor, PreparedInferenceInput],
        category: str,
        *,
        mode: str = "dual",
        allow_partial_failure: bool = True,
    ) -> DispatchResult:
        """Executes single or dual model inference with strict score-space separation."""
        t_total_start = time.perf_counter()
        norm_cat = validate_approved_category(category)
        norm_mode = _normalize_mode(mode)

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

        pc_pred: Optional[RunnerPrediction] = None
        unet_pred: Optional[RunnerPrediction] = None
        pc_err: Optional[str] = None
        unet_err: Optional[str] = None

        if norm_mode in ("patchcore", "dual"):
            try:
                pc_pred = self._patchcore_runner.predict(prepared, norm_cat)
            except InferenceError as exc:
                if norm_mode == "patchcore" or not allow_partial_failure:
                    raise
                pc_err = f"{type(exc).__name__}: {exc}"
                logger.warning("PatchCore partial failure for '%s': %s", norm_cat, pc_err)
            except Exception as exc:
                wrapped = ModelExecutionError(
                    f"PatchCore dispatch failed for '{norm_cat}': {exc}"
                )
                if norm_mode == "patchcore" or not allow_partial_failure:
                    raise wrapped from exc
                pc_err = f"{type(wrapped).__name__}: {wrapped}"
                logger.warning("PatchCore unexpected failure for '%s': %s", norm_cat, pc_err)

        if norm_mode in ("unet", "dual"):
            try:
                unet_pred = self._unet_runner.predict(prepared, norm_cat)
            except InferenceError as exc:
                if norm_mode == "unet" or not allow_partial_failure:
                    raise
                unet_err = f"{type(exc).__name__}: {exc}"
                logger.warning("U-Net partial failure for '%s': %s", norm_cat, unet_err)
            except Exception as exc:
                wrapped = ModelExecutionError(
                    f"U-Net dispatch failed for '{norm_cat}': {exc}"
                )
                if norm_mode == "unet" or not allow_partial_failure:
                    raise wrapped from exc
                unet_err = f"{type(wrapped).__name__}: {wrapped}"
                logger.warning("U-Net unexpected failure for '%s': %s", norm_cat, unet_err)

        errors: Dict[str, str] = {}
        if pc_err is not None:
            errors["patchcore"] = pc_err
        if unet_err is not None:
            errors["unet"] = unet_err

        if norm_mode == "dual" and pc_pred is None and unet_pred is None:
            raise ModelExecutionError(
                f"Both PatchCore and U-Net failed during dual dispatch for '{norm_cat}': {errors}"
            )

        total_ms = (time.perf_counter() - t_total_start) * 1000.0
        has_partial = bool(norm_mode == "dual" and errors)

        return DispatchResult(
            category=norm_cat,
            mode=norm_mode,
            protocol=self._registry.active_protocol,
            status="PARTIAL_FAILURE" if has_partial else "COMPLETED",
            success=not has_partial,
            partial_failure=has_partial,
            device=str(self._device),
            input_width=prepared.original_width,
            input_height=prepared.original_height,
            processed_width=prepared.processed_width,
            processed_height=prepared.processed_height,
            total_duration_ms=float(total_ms),
            patchcore_duration_ms=(
                pc_pred.inference_duration_ms if pc_pred is not None else None
            ),
            unet_duration_ms=(
                unet_pred.inference_duration_ms if unet_pred is not None else None
            ),
            patchcore_prediction=pc_pred,
            unet_prediction=unet_pred,
            errors=errors,
            original_rgb=prepared.original_rgb,
        )
