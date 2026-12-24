"""VisionInspect AI — SQL-Aggregated Analytics Overview Service."""

from __future__ import annotations

import datetime
from typing import Any, Callable, Dict, Optional

from fastapi import status
from sqlalchemy import func, select

from src.api.exceptions import APIServiceError
from src.api.schemas.analytics import (
    AnalyticsFilterSchema,
    AnalyticsOverviewResponse,
)
from src.database.exceptions import DatabaseNotConfiguredError
from src.database.models import InspectionORM, QCDecisionORM
from src.database.unit_of_work import AsyncUnitOfWork
from src.inference.base import UnsupportedCategoryError
from src.inference.registry import ModelRegistry


def _normalize_utc(dt: Optional[datetime.datetime]) -> Optional[datetime.datetime]:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=datetime.timezone.utc)
    return dt.astimezone(datetime.timezone.utc)


class AnalyticsService:
    """Computes dashboard overview metrics using SQL GROUP BY aggregations."""

    def __init__(
        self,
        *,
        registry: ModelRegistry,
        session_factory: Optional[Callable[[], Any]],
    ) -> None:
        self._registry = registry
        self._session_factory = session_factory

    def _require_session_factory(self) -> Callable[[], Any]:
        if self._session_factory is None:
            raise DatabaseNotConfiguredError(
                "DATABASE_URL is not configured; analytics require database persistence."
            )
        return self._session_factory

    async def get_overview(
        self,
        *,
        category: Optional[str] = None,
        start_date: Optional[datetime.datetime] = None,
        end_date: Optional[datetime.datetime] = None,
    ) -> AnalyticsOverviewResponse:
        norm_cat: Optional[str] = None
        if category is not None:
            norm_cat = category.strip().lower()
            if norm_cat not in self._registry.list_categories():
                raise UnsupportedCategoryError(
                    f"Unsupported category '{category}' in analytics filter."
                )

        start_utc = _normalize_utc(start_date)
        end_utc = _normalize_utc(end_date)
        if start_utc is not None and end_utc is not None and start_utc > end_utc:
            raise APIServiceError(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                error_code="ERR_INVALID_DATE_RANGE",
                message="start_date must be <= end_date.",
            )

        session_factory = self._require_session_factory()
        filters = []
        if norm_cat is not None:
            filters.append(InspectionORM.category == norm_cat)
        if start_utc is not None:
            filters.append(InspectionORM.created_at >= start_utc)
        if end_utc is not None:
            filters.append(InspectionORM.created_at <= end_utc)

        async with AsyncUnitOfWork(session_factory) as uow:
            session = uow.session

            cat_stmt = select(InspectionORM.category, func.count(InspectionORM.id)).group_by(
                InspectionORM.category
            )
            status_stmt = select(
                InspectionORM.lifecycle_status, func.count(InspectionORM.id)
            ).group_by(InspectionORM.lifecycle_status)
            mode_stmt = select(
                InspectionORM.execution_mode, func.count(InspectionORM.id)
            ).group_by(InspectionORM.execution_mode)

            if filters:
                cat_stmt = cat_stmt.where(*filters)
                status_stmt = status_stmt.where(*filters)
                mode_stmt = mode_stmt.where(*filters)

            cat_rows = (await session.execute(cat_stmt)).all()
            status_rows = (await session.execute(status_stmt)).all()
            mode_rows = (await session.execute(mode_stmt)).all()

            # Latest QC decision per inspection filtered cleanly in SQL
            latest_qc_subq = (
                select(
                    QCDecisionORM.inspection_id.label("insp_id"),
                    func.max(QCDecisionORM.decided_at).label("max_decided_at"),
                )
                .group_by(QCDecisionORM.inspection_id)
                .subquery()
            )
            disp_stmt = (
                select(QCDecisionORM.disposition, func.count(QCDecisionORM.id))
                .join(
                    latest_qc_subq,
                    (QCDecisionORM.inspection_id == latest_qc_subq.c.insp_id)
                    & (QCDecisionORM.decided_at == latest_qc_subq.c.max_decided_at),
                )
                .join(InspectionORM, InspectionORM.id == QCDecisionORM.inspection_id)
                .group_by(QCDecisionORM.disposition)
            )
            if filters:
                disp_stmt = disp_stmt.where(*filters)
            disp_rows = (await session.execute(disp_stmt)).all()

        counts_by_category: Dict[str, int] = {str(k): int(v) for k, v in cat_rows}
        counts_by_status: Dict[str, int] = {str(k): int(v) for k, v in status_rows}
        counts_by_mode: Dict[str, int] = {str(k): int(v) for k, v in mode_rows}
        counts_by_disposition: Dict[str, int] = {str(k): int(v) for k, v in disp_rows}

        total_insp = sum(counts_by_status.values())
        return AnalyticsOverviewResponse(
            filters=AnalyticsFilterSchema(
                category=norm_cat,
                start_date=start_utc,
                end_date=end_utc,
            ),
            total_inspections=total_insp,
            completed_inspections=counts_by_status.get("COMPLETED", 0),
            partial_failure_inspections=counts_by_status.get("PARTIAL_FAILURE", 0),
            failed_inspections=counts_by_status.get("FAILED", 0),
            counts_by_category=counts_by_category,
            counts_by_lifecycle_status=counts_by_status,
            counts_by_qc_disposition=counts_by_disposition,
            counts_by_model_mode=counts_by_mode,
        )
