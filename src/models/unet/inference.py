"""VisionInspect AI - Category-Specific U-Net Segmentation Inference Interface.

Provides an isolated prediction wrapper (`UNetSegmentor`) accepting raw images or tensors
for a single verified category and returning calibrated probability maps, thresholded
binary segmentation masks, and pixel-level summary metadata.

Does NOT introduce PASS/REVIEW/REJECT product disposition or couple with PatchCore.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
from PIL import Image

from src.preprocessing.preprocessor import ImagePreprocessConfig, ImagePreprocessor

from .architecture import ResNet18UNet
from .config import CategoryMismatchError, InvalidInputTensorError, validate_category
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
    ) -> None:
        if not isinstance(model, ResNet18UNet):
            raise TypeError(f"Expected ResNet18UNet, got {type(model).__name__}")
        if not (0.0 < float(threshold) < 1.0):
            raise ValueError(f"threshold must lie strictly in (0.0, 1.0), got {threshold}")

        self._model = model
        self._model.eval()
        self._category = model.category
        self._threshold = float(threshold)
        self._checkpoint_sha256 = checkpoint_sha256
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
        device: Optional[Union[str, torch.device]] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
    ) -> UNetSegmentor:
        """Securely loads a category-verified checkpoint and configures UNetSegmentor."""
        norm_cat = validate_category(expected_category)
        loaded = load_unet_checkpoint(
            checkpoint_path, expected_category=norm_cat, device=device
        )
        ckpt_thresh = loaded.metadata.get("val_threshold")
        active_thresh = float(threshold if threshold is not None else (ckpt_thresh if ckpt_thresh is not None else 0.5))
        return cls(
            model=loaded.model,
            threshold=active_thresh,
            preprocessor=preprocessor,
            checkpoint_sha256=loaded.checkpoint_sha256,
        )

    @property
    def category(self) -> str:
        return self._category

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def model(self) -> ResNet18UNet:
        return self._model

    @property
    def checkpoint_sha256(self) -> Optional[str]:
        return self._checkpoint_sha256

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
        )
