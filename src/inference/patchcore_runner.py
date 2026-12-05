"""VisionInspect AI — Protocol-B-Aware PatchCore Runtime Runner.

Consumes verified category manifests from Phase 5A ModelRegistry and delegates model
deserialization and nearest-neighbor anomaly scoring strictly to the existing public
PatchCoreModel, PatchCoreFeatureExtractor, and PatchCoreDecisionPolicy APIs.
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
    PatchCoreRawOutput,
    PreparedInferenceInput,
    RunnerPrediction,
    prepare_inference_input,
    resolve_inference_device,
    validate_approved_category,
)
from src.inference.registry import ModelRegistry, RegistryError
from src.models.patchcore.calibration import CalibrationResult, PatchCoreDecisionPolicy
from src.models.patchcore.feature_extractor import (
    PatchCoreFeatureExtractor,
    PretrainedWeightsUnavailableError,
)
from src.models.patchcore.model import PatchCoreModel, PatchCorePrediction
from src.models.patchcore.protocol_b import load_protocol_b_calibration
from src.preprocessing.preprocessor import ImagePreprocessConfig, ImagePreprocessor

logger = logging.getLogger(__name__)


class PatchCoreRunner(BaseModelRunner):
    """Category-isolated PatchCore runner enforcing verified Protocol B artifacts.

    Thread-safety:
        An internal `threading.RLock` guards lazy model loading, backbone reuse, and
        category cache lookups. Loaded ResNet18 features and memory banks remain frozen
        in `eval()` mode under `torch.inference_mode()`.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        *,
        device: Union[str, torch.device] = "cpu",
        backbone_checkpoint_path: Optional[Union[str, Path]] = None,
        preprocessor: Optional[ImagePreprocessor] = None,
    ) -> None:
        self._registry = registry
        self._device = (
            device
            if isinstance(device, torch.device)
            else resolve_inference_device(device)
        )
        self._backbone_ckpt_path = (
            Path(backbone_checkpoint_path) if backbone_checkpoint_path is not None else None
        )
        self._preprocessor = preprocessor or ImagePreprocessor(
            ImagePreprocessConfig(target_size=(256, 256))
        )
        self._lock = threading.RLock()
        self._shared_extractor: Optional[PatchCoreFeatureExtractor] = None
        self._models: Dict[str, PatchCoreModel] = {}
        self._policies: Dict[str, PatchCoreDecisionPolicy] = {}
        self._calibration_protocols: Dict[str, str] = {}
        self._artifact_sha256s: Dict[str, str] = {}

    @property
    def model_type(self) -> str:
        return "patchcore"

    @property
    def device(self) -> torch.device:
        return self._device

    def is_loaded(self, category: str) -> bool:
        norm_cat = validate_approved_category(category)
        with self._lock:
            return norm_cat in self._models

    def unload(self, category: Optional[str] = None) -> None:
        with self._lock:
            if category is None:
                self._models.clear()
                self._policies.clear()
                self._calibration_protocols.clear()
                self._artifact_sha256s.clear()
                self._shared_extractor = None
            else:
                norm_cat = validate_approved_category(category)
                self._models.pop(norm_cat, None)
                self._policies.pop(norm_cat, None)
                self._calibration_protocols.pop(norm_cat, None)
                self._artifact_sha256s.pop(norm_cat, None)

    def _get_or_init_extractor(self) -> PatchCoreFeatureExtractor:
        if self._shared_extractor is None:
            try:
                self._shared_extractor = PatchCoreFeatureExtractor(
                    pretrained=True,
                    checkpoint_path=self._backbone_ckpt_path,
                    device=self._device,
                )
            except PretrainedWeightsUnavailableError as exc:
                raise ModelInitializationError(
                    f"Pretrained ResNet18 weights unavailable for PatchCoreRunner: {exc}"
                ) from exc
            except Exception as exc:
                raise ModelInitializationError(
                    f"Failed to initialize PatchCoreFeatureExtractor: {exc}"
                ) from exc
        return self._shared_extractor

    def load(self, category: str) -> None:
        norm_cat = validate_approved_category(category)
        with self._lock:
            if norm_cat in self._models:
                return

            try:
                verification = self._registry.verify_category(norm_cat)
                manifest = self._registry.get_artifact_manifest(norm_cat)
            except RegistryError as exc:
                raise ArtifactVerificationError(
                    f"Registry verification failed for PatchCore '{norm_cat}': {exc}"
                ) from exc

            pc_manifest = manifest.patchcore
            try:
                if self._registry.active_protocol == "protocol_b":
                    calibration = load_protocol_b_calibration(
                        pc_manifest.calibration_path,
                        expected_model_sha256s={norm_cat: verification.patchcore_sha256},
                        require_all_approved=False,
                    )
                else:
                    calibration = CalibrationResult.load_json(
                        pc_manifest.calibration_path,
                        require_all_approved=False,
                    )
                policy = PatchCoreDecisionPolicy(calibration)
                extractor = self._get_or_init_extractor()
                model = PatchCoreModel.load(
                    path=pc_manifest.artifact_path,
                    category=norm_cat,
                    feature_extractor=extractor,
                    device=self._device,
                )
            except ModelInitializationError:
                raise
            except Exception as exc:
                raise ModelInitializationError(
                    f"Failed to load PatchCore artifacts for '{norm_cat}': {exc}"
                ) from exc

            self._models[norm_cat] = model
            self._policies[norm_cat] = policy
            self._calibration_protocols[norm_cat] = str(calibration.protocol)
            self._artifact_sha256s[norm_cat] = verification.patchcore_sha256

    def predict(
        self,
        image: Union[Path, str, bytes, Image.Image, torch.Tensor, PreparedInferenceInput],
        category: str,
    ) -> RunnerPrediction:
        norm_cat = validate_approved_category(category)
        with self._lock:
            self.load(norm_cat)
            model = self._models[norm_cat]
            policy = self._policies[norm_cat]
            calib_proto = self._calibration_protocols[norm_cat]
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
                tensor_dev = prepared.tensor.to(device=self._device)
                prediction: PatchCorePrediction = model.predict(tensor_dev)
        except Exception as exc:
            raise ModelExecutionError(
                f"PatchCore inference execution failed for '{norm_cat}': {exc}"
            ) from exc
        duration_ms = (time.perf_counter() - t_start) * 1000.0

        if prediction.category != norm_cat:
            raise ModelExecutionError(
                f"PatchCore output category mismatch: expected '{norm_cat}', got '{prediction.category}'."
            )

        score = float(prediction.image_score)
        if not math.isfinite(score):
            raise NonFiniteOutputError(
                f"PatchCore anomaly score is non-finite for '{norm_cat}': {score!r}"
            )

        amap_tensor = prediction.anomaly_map
        if amap_tensor.dim() != 4 or amap_tensor.shape[0] != 1 or amap_tensor.shape[1] != 1:
            raise InvalidOutputShapeError(
                f"Expected PatchCore anomaly_map shape (1, 1, H, W), got {tuple(amap_tensor.shape)}."
            )
        amap_2d = (
            amap_tensor.squeeze(0)
            .squeeze(0)
            .detach()
            .to(dtype=torch.float32, device="cpu")
            .numpy()
            .copy()
        )
        if amap_2d.shape != (prepared.processed_height, prepared.processed_width):
            raise InvalidOutputShapeError(
                f"PatchCore heatmap shape {amap_2d.shape} does not match expected "
                f"{(prepared.processed_height, prepared.processed_width)}."
            )
        if not bool(np.isfinite(amap_2d).all()):
            raise NonFiniteOutputError(
                f"PatchCore anomaly heatmap contains non-finite values for '{norm_cat}'."
            )
        amap_2d.setflags(write=False)

        decision = policy.evaluate(norm_cat, score)
        raw_out = PatchCoreRawOutput(
            category=norm_cat,
            protocol=self._registry.active_protocol,
            score_space=manifest.patchcore.score_space,
            anomaly_score=score,
            calibrated_threshold=float(decision.threshold),
            is_anomaly=bool(decision.is_anomaly),
            confidence_margin=float(decision.confidence_margin),
            anomaly_map=amap_2d,
            calibration_protocol=calib_proto,
            artifact_sha256=sha256,
        )

        return RunnerPrediction(
            category=norm_cat,
            model_type=self.model_type,
            artifact_sha256=sha256,
            protocol=self._registry.active_protocol,
            inference_duration_ms=float(duration_ms),
            input_width=prepared.original_width,
            input_height=prepared.original_height,
            processed_width=prepared.processed_width,
            processed_height=prepared.processed_height,
            device=str(self._device),
            success=True,
            patchcore_output=raw_out,
            unet_output=None,
        )
