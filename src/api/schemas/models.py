"""VisionInspect AI — Registered Model Metadata API Schemas."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, ConfigDict


class ModelArtifactStatusSchema(BaseModel):
    """Verified model availability and threshold metadata without filesystem paths."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    available: bool
    verified: bool
    backbone: Optional[str] = None
    score_space: str
    protocol: Optional[str] = None
    calibrated_threshold: Optional[float] = None
    artifact_sha256: Optional[str] = None
    verification_error: Optional[str] = None


class CategoryModelsSchema(BaseModel):
    """Per-category catalog entry exposing PatchCore and U-Net verification states."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: str
    supported_modes: List[str]
    patchcore: ModelArtifactStatusSchema
    unet: ModelArtifactStatusSchema


class ModelsCatalogResponse(BaseModel):
    """Top-level response for GET /models."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    active_protocol: str
    categories: List[CategoryModelsSchema]
