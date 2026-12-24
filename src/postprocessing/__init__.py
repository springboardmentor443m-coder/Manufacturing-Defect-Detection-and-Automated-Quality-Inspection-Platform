"""VisionInspect AI — OpenCV Post-Processing & Visual Evidence Package."""

from .geometry import (
    COORDINATE_CONVENTION,
    DefectComponent,
    InvalidMaskError,
    PostProcessingError,
    extract_connected_components,
    validate_and_normalize_binary_mask,
)
from .postprocessor import (
    DefectPostProcessor,
    MaskPostProcessConfig,
    MaskPostProcessResult,
    PatchCoreDisplayHeatmap,
    prepare_patchcore_display_heatmap,
)
from .visualizer import InspectionVisualizer, VisualEvidenceBundle, VisualizationError

__all__ = [
    "COORDINATE_CONVENTION",
    "DefectComponent",
    "DefectPostProcessor",
    "InspectionVisualizer",
    "InvalidMaskError",
    "MaskPostProcessConfig",
    "MaskPostProcessResult",
    "PatchCoreDisplayHeatmap",
    "PostProcessingError",
    "VisualEvidenceBundle",
    "VisualizationError",
    "extract_connected_components",
    "prepare_patchcore_display_heatmap",
    "validate_and_normalize_binary_mask",
]
