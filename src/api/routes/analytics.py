"""VisionInspect AI — Inspection Analytics HTTP Routes."""

from __future__ import annotations

import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query

from src.api.dependencies import get_analytics_service, require_authenticated_user
from src.api.schemas.analytics import AnalyticsOverviewResponse
from src.api.services import AnalyticsService, AuthenticatedContext

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get(
    "/overview",
    response_model=AnalyticsOverviewResponse,
    summary="Retrieve database-aggregated inspection lifecycle and QC disposition counts",
)
async def get_analytics_overview(
    category: Optional[str] = Query(default=None),
    start_date: Optional[datetime.datetime] = Query(default=None),
    end_date: Optional[datetime.datetime] = Query(default=None),
    _auth: AuthenticatedContext = Depends(require_authenticated_user),
    service: AnalyticsService = Depends(get_analytics_service),
) -> AnalyticsOverviewResponse:
    return await service.get_overview(
        category=category,
        start_date=start_date,
        end_date=end_date,
    )
