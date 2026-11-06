"""Quality Control module (Module 6): pass/fail decisions, review workflow, lot disposition.

Decision rules (per image)
    no defect detected                       → PASS     release to next stage
    defect, severity Low      (0–39)         → ACCEPT   cosmetic; ship with note
    defect, severity Medium   (40–59)        → REVIEW   inspection review required
    defect, severity High     (60–79)        → REWORK   repair or rework
    defect, severity Critical (80–100)       → REJECT   scrap + trigger quality inspection workflow
    confidence < 70 (any defect)             → REVIEW   manual review, with the rule-based
                                                         decision kept as `proposed_decision`

Pass outcomes: pass, accept · Fail outcomes: rework, reject · Pending: review (until resolved).
"""

from __future__ import annotations

from datetime import datetime, timezone

from app.ml import service as ml
from app.models import QualityAssessment
from app.services import severity

DECISIONS = ("pass", "accept", "review", "rework", "reject")
PASSING = {"pass", "accept"}
FAILING = {"rework", "reject"}

LEVEL_DECISION = {"low": "accept", "medium": "review", "high": "rework", "critical": "reject"}
DECISION_ACTION = {
    "pass": "Release to next production stage",
    "accept": "Minor cosmetic defect: accept and log",
    "review": "Hold for inspection review",
    "rework": "Send to repair / rework station",
    "reject": "Reject product and trigger quality inspection workflow",
}

# Lot (batch) disposition — acceptable quality level for the share of failed parts.
LOT_AQL = 0.05


def assess(category: str, model, img, prediction) -> dict:
    """Build the assessment fields for one inspected image (prediction = PatchCore Prediction)."""
    if not prediction.is_defective:
        return dict(defect_type=None, type_probability=None, type_top=[], classifier_version=None,
                    size_score=0.0, location_score=0.0, type_score=0.0, confidence_score=round(100 * (1 - severity.detection_certainty(prediction.normalized)), 1),
                    severity_score=0.0, severity_level="none", proposed_decision="pass", decision="pass",
                    action=DECISION_ACTION["pass"], needs_review=False, review_status="not_required", final_decision="pass")

    cls = ml.classify(category, model, img, scored=getattr(prediction, "scored", None))
    dtype = cls["defect_type"] if cls else None
    prob = cls["probability"] if cls else None
    raw_area = sum(r.get("area", 0.0) for r in prediction.regions)
    area = ml.calibrated_area(category, raw_area)  # heatmap regions overstate the true defect size
    sev = severity.assess(category, prediction.normalized, prediction.regions, dtype, prob, area=area)
    proposed = LEVEL_DECISION[sev["severity_level"]]
    needs_review = sev["needs_review"] or cls is None
    decision = "review" if needs_review else proposed
    action = DECISION_ACTION[decision]
    if needs_review and proposed != "review":
        action = f"Manual review: low confidence ({sev['confidence_score']:.0f}). Suggested: {proposed}"
    return dict(
        defect_type=dtype, type_probability=round(prob, 4) if prob is not None else None,
        type_top=cls["top"] if cls else [], classifier_version=ml.CLASSIFIER_VERSION if cls else None,
        size_score=sev["size_score"], location_score=sev["location_score"], type_score=sev["type_score"],
        confidence_score=sev["confidence_score"], severity_score=sev["severity_score"], severity_level=sev["severity_level"],
        proposed_decision=proposed, decision=decision, action=action, needs_review=needs_review,
        review_status="pending" if decision == "review" else "not_required",
        final_decision=None if decision == "review" else decision,
    )


def save_assessment(image, fields: dict) -> QualityAssessment:
    fields = {**fields, "reviewed_by_id": None, "reviewed_at": None, "review_note": None}
    if image.assessment is None:
        image.assessment = QualityAssessment(**fields)
    else:
        for k, v in fields.items():
            setattr(image.assessment, k, v)
    return image.assessment


def resolve_review(a: QualityAssessment, decision: str, user, note: str | None) -> QualityAssessment:
    if decision not in DECISIONS or decision == "review":
        raise ValueError("decision must be one of pass, accept, rework, reject")
    a.final_decision = decision
    a.review_status = "resolved"
    a.reviewed_by_id = user.id
    a.reviewed_at = datetime.now(timezone.utc)
    a.review_note = (note or "").strip()[:500] or None
    a.action = DECISION_ACTION[decision] + f" (reviewed by {user.full_name})"
    return a


def outcome(a: QualityAssessment | None) -> str:
    """pass | fail | pending | unassessed"""
    if a is None:
        return "unassessed"
    d = a.final_decision or a.decision
    return "pass" if d in PASSING else "fail" if d in FAILING else "pending"


def lot_disposition(assessments: list[QualityAssessment]) -> dict:
    """Batch-level verdict from the per-part outcomes."""
    n = len(assessments)
    if n == 0:
        return {"status": "not_inspected", "label": "Not inspected", "assessed": 0}
    counts = {k: 0 for k in ("pass", "fail", "pending")}
    for a in assessments:
        counts[outcome(a)] += 1
    critical = sum(1 for a in assessments if a.severity_level == "critical")
    return disposition_from_counts(counts["pass"], counts["fail"], counts["pending"], critical)


def disposition_from_counts(passed: int, failed: int, pending: int, critical: int) -> dict:
    """Lot verdict from outcome counts (lets list endpoints aggregate in SQL instead of loading rows)."""
    n = passed + failed + pending
    if n == 0:
        return {"status": "not_inspected", "label": "Not inspected", "assessed": 0}
    fail_rate = failed / n
    if pending:
        status, label = "on_hold", f"On hold: {pending} part(s) awaiting review"
    elif critical and fail_rate > LOT_AQL:
        status, label = "rejected", "Lot rejected: failure rate above AQL with critical defects"
    elif fail_rate > LOT_AQL:
        status, label = "conditional", "Conditional: 100% sort required before release"
    else:
        status, label = "released", "Lot released"
    return {"status": status, "label": label, "assessed": n, "pass": passed, "fail": failed, "pending": pending,
            "critical": critical, "fail_rate": round(fail_rate, 4), "yield": round(passed / n, 4), "aql": LOT_AQL}
