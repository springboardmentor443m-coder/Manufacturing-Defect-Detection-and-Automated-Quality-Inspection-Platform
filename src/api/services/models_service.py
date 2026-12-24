"""VisionInspect AI — Model Catalog & Verification Status Service."""

from __future__ import annotations

from typing import List

from src.api.schemas.models import (
    CategoryModelsSchema,
    ModelArtifactStatusSchema,
    ModelsCatalogResponse,
)
from src.inference.registry import ModelRegistry, RegistryError


class ModelsCatalogService:
    """Exposes ModelRegistry verification status without exposing filesystem paths."""

    def __init__(self, *, registry: ModelRegistry) -> None:
        self._registry = registry

    def get_catalog(self) -> ModelsCatalogResponse:
        entries: List[CategoryModelsSchema] = []
        for cat in self._registry.list_categories():
            cfg = self._registry.get_category_config(cat)
            try:
                ver = self._registry.verify_category(cat)
                pc_status = ModelArtifactStatusSchema(
                    available=True,
                    verified=True,
                    backbone=cfg.patchcore.backbone,
                    score_space=cfg.patchcore.score_space,
                    protocol=ver.active_protocol,
                    calibrated_threshold=ver.patchcore_threshold,
                    artifact_sha256=ver.patchcore_sha256,
                    verification_error=None,
                )
                unet_status = ModelArtifactStatusSchema(
                    available=True,
                    verified=True,
                    backbone=cfg.unet.backbone,
                    score_space=cfg.unet.score_space,
                    protocol=None,
                    calibrated_threshold=ver.unet_threshold,
                    artifact_sha256=ver.unet_sha256,
                    verification_error=None,
                )
                supported_modes = ["patchcore", "unet", "dual"]
            except RegistryError as exc:
                safe_err = f"{type(exc).__name__}: artifact verification failed"
                pc_status = ModelArtifactStatusSchema(
                    available=False,
                    verified=False,
                    backbone=cfg.patchcore.backbone,
                    score_space=cfg.patchcore.score_space,
                    protocol=cfg.active_protocol,
                    calibrated_threshold=None,
                    artifact_sha256=None,
                    verification_error=safe_err,
                )
                unet_status = ModelArtifactStatusSchema(
                    available=False,
                    verified=False,
                    backbone=cfg.unet.backbone,
                    score_space=cfg.unet.score_space,
                    protocol=None,
                    calibrated_threshold=None,
                    artifact_sha256=None,
                    verification_error=safe_err,
                )
                supported_modes = []

            entries.append(
                CategoryModelsSchema(
                    category=cat,
                    supported_modes=supported_modes,
                    patchcore=pc_status,
                    unet=unet_status,
                )
            )

        return ModelsCatalogResponse(
            active_protocol=self._registry.active_protocol,
            categories=entries,
        )
