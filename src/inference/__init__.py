"""VisionInspect AI — Inference Package.

Eagerly exposes lightweight registry contracts without importing PyTorch. Runner,
dispatcher, and tensor contracts are lazily resolved via PEP 562 `__getattr__`
so metadata-only tools can use `ModelRegistry` without PyTorch initialization cost.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from .registry import (
    APPROVED_CATEGORIES,
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    CategoryModelConfig,
    InvalidArtifactPathError,
    ModelRegistry,
    PatchCoreArtifactManifest,
    PreprocessingMetadata,
    ProtocolConfigurationError,
    RegistryError,
    UNetArtifactManifest,
    UnknownCategoryError,
    VerificationResult,
)

if TYPE_CHECKING:
    from .base import (
        ArtifactVerificationError,
        BaseModelRunner,
        InferenceError,
        InvalidImageInputError,
        InvalidOutputShapeError,
        ModelExecutionError,
        ModelInitializationError,
        NonFiniteOutputError,
        PatchCoreRawOutput,
        PreparedInferenceInput,
        PreprocessingFailedError,
        RunnerPrediction,
        UNetRawOutput,
        UnsupportedCategoryError,
        UnsupportedModelTypeError,
        prepare_inference_input,
        resolve_inference_device,
    )
    from .dispatcher import SUPPORTED_DISPATCH_MODES, DispatchMode, DispatchResult, InferenceDispatcher
    from .patchcore_runner import PatchCoreRunner
    from .unet_runner import UNetRunner

_LAZY_SUBMODULES = {
    "ArtifactVerificationError": ".base",
    "BaseModelRunner": ".base",
    "InferenceError": ".base",
    "InvalidImageInputError": ".base",
    "InvalidOutputShapeError": ".base",
    "ModelExecutionError": ".base",
    "ModelInitializationError": ".base",
    "NonFiniteOutputError": ".base",
    "PatchCoreRawOutput": ".base",
    "PreparedInferenceInput": ".base",
    "PreprocessingFailedError": ".base",
    "RunnerPrediction": ".base",
    "UNetRawOutput": ".base",
    "UnsupportedCategoryError": ".base",
    "UnsupportedModelTypeError": ".base",
    "prepare_inference_input": ".base",
    "resolve_inference_device": ".base",
    "SUPPORTED_DISPATCH_MODES": ".dispatcher",
    "DispatchMode": ".dispatcher",
    "DispatchResult": ".dispatcher",
    "InferenceDispatcher": ".dispatcher",
    "PatchCoreRunner": ".patchcore_runner",
    "UNetRunner": ".unet_runner",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_SUBMODULES:
        mod = importlib.import_module(_LAZY_SUBMODULES[name], __name__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "APPROVED_CATEGORIES",
    "ArtifactIntegrityError",
    "ArtifactNotFoundError",
    "ArtifactVerificationError",
    "BaseModelRunner",
    "CategoryModelConfig",
    "DispatchMode",
    "DispatchResult",
    "InferenceDispatcher",
    "InferenceError",
    "InvalidArtifactPathError",
    "InvalidImageInputError",
    "InvalidOutputShapeError",
    "ModelExecutionError",
    "ModelInitializationError",
    "ModelRegistry",
    "NonFiniteOutputError",
    "PatchCoreArtifactManifest",
    "PatchCoreRawOutput",
    "PatchCoreRunner",
    "PreparedInferenceInput",
    "PreprocessingFailedError",
    "PreprocessingMetadata",
    "ProtocolConfigurationError",
    "RegistryError",
    "RunnerPrediction",
    "SUPPORTED_DISPATCH_MODES",
    "UNetArtifactManifest",
    "UNetRawOutput",
    "UNetRunner",
    "UnknownCategoryError",
    "UnsupportedCategoryError",
    "UnsupportedModelTypeError",
    "VerificationResult",
    "prepare_inference_input",
    "resolve_inference_device",
]
