def severity_level(score: float) -> str:
    if score >= 80:
        return "critical"
    if score >= 60:
        return "high"
    if score >= 40:
        return "medium"
    return "low"


def calculate_severity(size: float, location: float, defect_type: float, confidence_pct: float) -> float:
    # Inputs expected 0-100
    return round(size * 0.30 + location * 0.25 + defect_type * 0.25 + confidence_pct * 0.20, 2)


def recommended_action(level: str) -> str:
    return {
        "critical": "Reject product and trigger quality inspection workflow",
        "high": "Repair or rework recommended",
        "medium": "Inspection review required",
        "low": "Product generally acceptable",
    }.get(level, "Inspection review required")


def decision_from_level(level: str | None) -> str:
    if level == "critical":
        return "fail"
    if level in ("high", "medium"):
        return "review"
    if level == "low":
        return "pass"
    return "review"
