"""VisionInspect AI — Model Registry Metadata HTTP Routes."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from src.api.dependencies import get_models_service
from src.api.schemas.models import ModelsCatalogResponse
from src.api.services import ModelsCatalogService

router = APIRouter(prefix="/models", tags=["Models"])


@router.get(
    "",
    response_model=ModelsCatalogResponse,
    summary="List approved categories, verified model availability, protocols, and thresholds",
)
def get_models_catalog(
    service: ModelsCatalogService = Depends(get_models_service),
) -> ModelsCatalogResponse:
    return service.get_catalog()
