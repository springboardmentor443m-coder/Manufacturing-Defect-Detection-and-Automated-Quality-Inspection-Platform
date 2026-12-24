"""VisionInspect AI — Analytics Overview API Schema."""

from __future__ import annotations

import datetime
from typing import Dict, Optional

from pydantic import BaseModel, ConfigDict


class AnalyticsFilterSchema(BaseModel):
    """Echoes validated filters applied to analytics aggregation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    category: Optional[str] = None
    start_date: Optional[datetime.datetime] = None
    end_date: Optional[datetime.datetime] = None


class AnalyticsOverviewResponse(BaseModel):
    """Aggregated counts computed solely from persisted SQL records."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    filters: AnalyticsFilterSchema
    total_inspections: int
    completed_inspections: int
    partial_failure_inspections: int
    failed_inspections: int
    counts_by_category: Dict[str, int]
    counts_by_lifecycle_status: Dict[str, int]
    counts_by_qc_disposition: Dict[str, int]
    counts_by_model_mode: Dict[str, int]
