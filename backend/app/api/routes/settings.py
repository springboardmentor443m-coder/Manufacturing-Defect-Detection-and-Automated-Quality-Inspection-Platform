"""Settings and quality-control rules configuration routes."""

from fastapi import APIRouter, HTTPException, status

from app.services.quality_rules import (
    QualityRulesConfig,
    get_quality_rules,
    update_quality_rules,
)

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("/rules", response_model=QualityRulesConfig)
def read_quality_rules() -> QualityRulesConfig:
    """Return active configurable quality-control decision rules."""
    return get_quality_rules()


@router.put("/rules", response_model=QualityRulesConfig)
def save_quality_rules(payload: QualityRulesConfig) -> QualityRulesConfig:
    """Update and persist configurable quality-control decision rules."""
    try:
        return update_quality_rules(payload)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
