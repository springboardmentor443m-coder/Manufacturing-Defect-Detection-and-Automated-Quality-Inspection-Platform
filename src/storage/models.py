"""VisionInspect AI — Artifact Storage Types and Immutable Metadata Models."""

from __future__ import annotations

import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field


class ArtifactType(str, Enum):
    """Supported binary artifact categories generated or ingested by VisionInspect AI."""

    ORIGINAL_IMAGE = "original_image"
    PATCHCORE_HEATMAP = "patchcore_heatmap"
    UNET_PROBABILITY_MAP = "unet_probability_map"
    UNET_BINARY_MASK = "unet_binary_mask"
    UNET_BBOX_OVERLAY = "unet_bbox_overlay"
    COMPOSITE_VISUALIZATION = "composite_visualization"


class StoredArtifactMetadata(BaseModel):
    """Immutable cryptographic descriptor returned after persisting an external artifact."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    artifact_type: ArtifactType
    storage_key: str
    content_type: str
    size_bytes: int = Field(ge=1)
    sha256: str = Field(min_length=64, max_length=64)
    created_at: datetime.datetime
