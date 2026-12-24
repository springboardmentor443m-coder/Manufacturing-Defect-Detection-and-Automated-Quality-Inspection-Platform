"""VisionInspect AI - Category-Specific U-Net Segmentation Inference Interface.

Provides an isolated prediction wrapper (`UNetSegmentor`) accepting raw images or tensors
for a single verified category and returning calibrated probability maps, thresholded
binary segmentation masks, and pixel-level summary metadata.

Does NOT introduce PASS/REVIEW/REJECT product disposition or couple with PatchCore.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from src.preprocessing.preprocessor import ImagePreprocessConfig, ImagePreprocessor

from .architecture import ResNet18UNet
from .config import (
    CalibratedThresholdError,
    CategoryMismatchError,
    InvalidInputTensorError,
    WeightStatus,
    validate_category,
)
from .evaluation import CalibratedThresholdResult, load_calibrated_threshold
from .trainer import load_unet_checkpoint

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class UNetPredictionResult:
    """Structured pixel-level defect segmentation output for a single image."""

    category: str
    threshold: float
    probability_map: torch.Tensor     # (H, W) float32 on CPU in [0.0, 1.0]
    binary_mask: torch.Tensor         # (H, W) float32 on CPU in {0.0, 1.0}
    predicted_defect_pixels: int
    predicted_defect_area_pct: float
    max_probability: float
    mean_probability: float
    original_image_size: Optional[Tuple[int, int]] = None
    checkpoint_sha256: Optional[str] = None
    latency_ms: float = 0.0
    threshold_source: Optional[str] = None

    @property
    def probability_map_numpy(self) -> np.ndarray:
        """Returns defensive NumPy copy of continuous probability map (H, W)."""
        return self.probability_map.detach().cpu().numpy().copy()

    @property
    def binary_mask_numpy(self) -> np.ndarray:
        """Returns defensive NumPy copy of thresholded binary mask (H, W)."""
        return self.binary_mask.detach().cpu().numpy().copy()

    def to_dict(self, include_maps: bool = False) -> Dict[str, Any]:
        """Serializes segmentation prediction metadata into JSON-compatible dictionary."""
        payload: Dict[str, Any] = {
            "category": self.category,
            "threshold": self.threshold,
            "predicted_defect_pixels": self.predicted_defect_pixels,
            "predicted_defect_area_pct": self.predicted_defect_area_pct,
            "max_probability": self.max_probability,
            "mean_probability": self.mean_probability,
            "original_image_size": list(self.original_image_size) if self.original_image_size else None,
            "checkpoint_sha256": self.checkpoint_sha256,
            "threshold_source": self.threshold_source,
            "latency_ms": self.latency_ms,
            "map_shape": list(self.probability_map.shape),
        }
        if include_maps:
            payload["probability_map"] = self.probability_map.detach().cpu().tolist()
            payload["binary_mask"] = self.binary_mask.detach().cpu().tolist()
        return payload


class UNetSegmentor:
    """Category-specific inference wrapper for ResNet18UNet."""

    def __init__(
        self,
        model: ResNet18UNet,
        *,
        threshold: float = 0.5,
        preprocessor: Optional[ImagePreprocessor] = None,
        checkpoint_sha256: Optional[str] = None,
        threshold_source: str = "explicit",
        schema_version: Optional[str] = None,
        pretrained_initialization: Optional[bool] = None,
        checkpoint_weights_loaded: Optional[bool] = None,
        calibration: Optional[CalibratedThresholdResult] = None,
    ) -> None:
        if not isinstance(model, ResNet18UNet):
            raise TypeError(f"Expected ResNet18UNet, got {type(model).__name__}")
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not math.isfinite(float(threshold))
            or not (0.0 <= float(threshold) <= 1.0)
        ):
            raise CalibratedThresholdError(
                f"threshold must be numeric and finite within [0.0, 1.0], got {threshold!r}"
            )
        if calibration is not None and calibration.category != model.category:
            raise CategoryMismatchError(
                f"Calibration category '{calibration.category}' mismatches model category '{model.category}'."
            )

        self._model = model
        self._model.eval()
        self._category = model.category
        self._threshold = float(threshold)
        self._checkpoint_sha256 = checkpoint_sha256 or model.loaded_checkpoint_sha256
        self._threshold_source = str(threshold_source)
        self._schema_version = schema_version
        self._pretrained_initialization = (
            model.pretrained_initialization
            if pretrained_initialization is None
            else bool(pretrained_initialization)
        )
        self._checkpoint_weights_loaded = (
            model.checkpoint_weights_loaded
            if checkpoint_weights_loaded is None
            else bool(checkpoint_weights_loaded)
        )
        self._calibration = calibration
        self._preprocessor = preprocessor or ImagePreprocessor(
            ImagePreprocessConfig(
                target_size=model.config.input_size,
                mean=model.config.normalization.mean,
                std=model.config.normalization.std,
            )
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        *,
        expected_category: str,
        threshold: Optional[float] = None,
        reports_dir: Optional[Union[str, Path]] = None,
        validation_metrics_path: Optional[Union[str, Path]] = None,
        threshold_sweep_path: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
    ) -> UNetSegmentor:
        """Securely loads a category-verified checkpoint and calibrated threshold into UNetSegmentor.

        If `threshold` is omitted (`None`), loads and cross-checks the category-specific
        calibrated threshold from `validation_metrics.json` and `threshold_sweep.json`.
        Never silently falls back to 0.50.
        """
        norm_cat = validate_category(expected_category)
        loaded = load_unet_checkpoint(
            checkpoint_path, expected_category=norm_cat, device=device
        )

        calib: Optional[CalibratedThresholdResult] = None
        if threshold is not None:
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(float(threshold))
                or not (0.0 <= float(threshold) <= 1.0)
            ):
                raise CalibratedThresholdError(
                    f"Explicit threshold override must be numeric, finite, and in [0.0, 1.0], got {threshold!r}"
                )
            active_thresh = float(threshold)
            thresh_source = "explicit_override"
        else:
            calib = load_calibrated_threshold(
                norm_cat,
                reports_dir=reports_dir,
                validation_metrics_path=validation_metrics_path,
                threshold_sweep_path=threshold_sweep_path,
            )
            active_thresh = calib.threshold
            thresh_source = calib.threshold_source
            if calib.checkpoint_sha256 and calib.checkpoint_sha256 != loaded.checkpoint_sha256:
                logger.warning(
                    "Loaded checkpoint SHA-256 (%s) differs from calibration report checkpoint_sha256 (%s) for '%s'.",
                    loaded.checkpoint_sha256,
                    calib.checkpoint_sha256,
                    norm_cat,
                )

        return cls(
            model=loaded.model,
            threshold=active_thresh,
            preprocessor=preprocessor,
            checkpoint_sha256=loaded.checkpoint_sha256,
            threshold_source=thresh_source,
            schema_version=loaded.metadata.get("schema_version"),
            pretrained_initialization=loaded.pretrained_initialization,
            checkpoint_weights_loaded=loaded.checkpoint_weights_loaded,
            calibration=calib,
        )

    @property
    def category(self) -> str:
        return self._category

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def threshold_source(self) -> str:
        return self._threshold_source

    @property
    def model(self) -> ResNet18UNet:
        return self._model

    @property
    def architecture(self) -> str:
        return "ResNet18UNet"

    @property
    def checkpoint_sha256(self) -> Optional[str]:
        return self._checkpoint_sha256

    @property
    def pretrained_initialization(self) -> bool:
        return self._pretrained_initialization

    @property
    def checkpoint_weights_loaded(self) -> bool:
        return self._checkpoint_weights_loaded

    @property
    def weight_status(self) -> WeightStatus:
        return self._model.weight_status

    @property
    def schema_version(self) -> Optional[str]:
        return self._schema_version

    @property
    def calibration(self) -> Optional[CalibratedThresholdResult]:
        return self._calibration

    @property
    def metadata(self) -> Dict[str, Any]:
        """Returns a defensive snapshot of model, checkpoint, and threshold provenance."""
        calib_ckpt_sha = self._calibration.checkpoint_sha256 if self._calibration else None
        return {
            "category": self._category,
            "architecture": self.architecture,
            "encoder_name": self._model.config.encoder_name,
            "input_size": list(self._model.config.input_size),
            "schema_version": self._schema_version,
            "checkpoint_sha256": self._checkpoint_sha256,
            "weight_status": self._model.weight_status.value,
            "is_pretrained": self._model.is_pretrained,
            "pretrained_initialization": self._pretrained_initialization,
            "checkpoint_weights_loaded": self._checkpoint_weights_loaded,
            "threshold": self._threshold,
            "threshold_source": self._threshold_source,
            "validation_metrics_sha256": (
                self._calibration.validation_metrics_sha256 if self._calibration else None
            ),
            "threshold_sweep_sha256": (
                self._calibration.threshold_sweep_sha256 if self._calibration else None
            ),
            "checkpoint_matches_calibration_report": (
                (self._checkpoint_sha256 == calib_ckpt_sha)
                if (self._checkpoint_sha256 and calib_ckpt_sha)
                else None
            ),
        }

    @torch.no_grad()
    def predict(
        self,
        image: Union[Path, str, bytes, Image.Image, torch.Tensor],
        category: Optional[str] = None,
    ) -> UNetPredictionResult:
        """Runs pixel-level segmentation inference on a single image for this category."""
        t0 = time.perf_counter()

        if category is not None:
            norm_cat = validate_category(category)
            if norm_cat != self._category:
                raise CategoryMismatchError(
                    f"Category mismatch in UNetSegmentor: loaded for '{self._category}', "
                    f"but requested '{norm_cat}'."
                )

        self._model.eval()
        orig_size: Optional[Tuple[int, int]] = None

        if isinstance(image, torch.Tensor):
            tensor = image
            if tensor.dim() == 3:
                tensor = tensor.unsqueeze(0)
            elif tensor.dim() != 4:
                raise InvalidInputTensorError(
                    f"Expected 3D (3, H, W) or 4D (1, 3, H, W) tensor, got {tensor.dim()}D {tuple(tensor.shape)}"
                )
            if tensor.shape[0] != 1:
                raise InvalidInputTensorError(
                    f"UNetSegmentor.predict() supports batch_size=1, got {tensor.shape[0]}"
                )
            orig_size = (int(tensor.shape[3]), int(tensor.shape[2]))
        else:
            prep = self._preprocessor.preprocess(image)
            tensor = prep.tensor.unsqueeze(0)
            orig_size = prep.original_size

        logits = self._model(tensor.to(self._model.device))
        probs_2d = torch.sigmoid(logits).squeeze(0).squeeze(0).detach().cpu().to(torch.float32).clone()
        mask_2d = (probs_2d >= self._threshold).to(torch.float32).clone()

        fg_pixels = int(mask_2d.sum().item())
        total_pixels = int(mask_2d.numel())
        area_pct = (fg_pixels / total_pixels) * 100.0 if total_pixels > 0 else 0.0

        return UNetPredictionResult(
            category=self._category,
            threshold=self._threshold,
            probability_map=probs_2d,
            binary_mask=mask_2d,
            predicted_defect_pixels=fg_pixels,
            predicted_defect_area_pct=area_pct,
            max_probability=float(probs_2d.max().item()),
            mean_probability=float(probs_2d.mean().item()),
            original_image_size=orig_size,
            checkpoint_sha256=self._checkpoint_sha256,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            threshold_source=self._threshold_source,
        )
