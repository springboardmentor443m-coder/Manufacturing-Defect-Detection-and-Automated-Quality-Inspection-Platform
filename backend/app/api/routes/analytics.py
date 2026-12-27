"""Operational analytics endpoints computed strictly from stored inspection records."""

from collections import defaultdict
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends
from sqlalchemy import desc
from sqlalchemy.orm import Session

from app.api.routes.inspections import record_to_response
from app.database.database import get_db
from app.database.models import InspectionRecord
from app.schemas.inspection import (
    AnalyticsOverviewResponse,
    CategoryDistributionItem,
    DailyCountItem,
    ModelUsageItem,
)

router = APIRouter(prefix="/analytics", tags=["analytics"])


@router.get("/overview", response_model=AnalyticsOverviewResponse)
def get_analytics_overview(
    date_from: Optional[datetime] = None,
    date_to: Optional[datetime] = None,
    model_name: Optional[str] = None,
    decision: Optional[str] = None,
    db: Session = Depends(get_db),
) -> AnalyticsOverviewResponse:
    """Return operational inspection analytics from SQLite records with optional filters."""
    query = db.query(InspectionRecord)
    if date_from is not None:
        query = query.filter(InspectionRecord.created_at >= date_from)
    if date_to is not None:
        query = query.filter(InspectionRecord.created_at <= date_to)
    if model_name:
        query = query.filter(InspectionRecord.model_name == model_name.strip().lower())
    if decision:
        query = query.filter(InspectionRecord.decision == decision.strip().upper())

    records = query.order_by(desc(InspectionRecord.created_at)).all()

    total = len(records)
    decision_counts = {"PASS": 0, "REVIEW": 0, "REWORK": 0, "REJECT": 0}
    daily_map: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "passed": 0, "review": 0, "rework": 0, "reject": 0}
    )
    category_map: dict[str, int] = defaultdict(int)
    model_stats: dict[str, dict[str, float]] = defaultdict(
        lambda: {"count": 0, "latency_sum": 0.0, "score_sum": 0.0}
    )

    for rec in records:
        dec = (rec.decision or "REVIEW").upper()
        if dec in decision_counts:
            decision_counts[dec] += 1

        day_key = rec.created_at.strftime("%Y-%m-%d")
        daily_map[day_key]["total"] += 1
        if dec == "PASS":
            daily_map[day_key]["passed"] += 1
        elif dec == "REVIEW":
            daily_map[day_key]["review"] += 1
        elif dec == "REWORK":
            daily_map[day_key]["rework"] += 1
        elif dec == "REJECT":
            daily_map[day_key]["reject"] += 1

        category_map[rec.category] += 1

        m_entry = model_stats[rec.model_name]
        m_entry["count"] += 1
        m_entry["latency_sum"] += float(rec.inference_time_ms)
        m_entry["score_sum"] += float(rec.anomaly_score)

    non_pass = total - decision_counts["PASS"]
    defect_detection_rate = round((non_pass / total) * 100.0, 2) if total > 0 else 0.0

    daily_counts = [
        DailyCountItem(date=day, **counts)
        for day, counts in sorted(daily_map.items())
    ]

    category_distribution = [
        CategoryDistributionItem(category=cat, count=count)
        for cat, count in sorted(category_map.items())
    ]

    model_usage = [
        ModelUsageItem(
            model_name=name,
            count=int(stats["count"]),
            avg_inference_time_ms=round(stats["latency_sum"] / stats["count"], 2),
            avg_anomaly_score=round(stats["score_sum"] / stats["count"], 4),
        )
        for name, stats in sorted(model_stats.items())
    ]

    return AnalyticsOverviewResponse(
        total_inspections=total,
        passed_count=decision_counts["PASS"],
        review_count=decision_counts["REVIEW"],
        rework_count=decision_counts["REWORK"],
        reject_count=decision_counts["REJECT"],
        defect_detection_rate=defect_detection_rate,
        decision_breakdown=decision_counts,
        daily_counts=daily_counts,
        category_distribution=category_distribution,
        model_usage=model_usage,
        recent_inspections=[record_to_response(r) for r in records[:10]],
    )
