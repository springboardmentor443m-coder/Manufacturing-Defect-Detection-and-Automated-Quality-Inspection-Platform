def calculate_severity(size: float, location: float, defect_type: float, confidence: float) -> dict:
    """Scores are expected on a 0-100 scale, following the project specification."""
    values = [size, location, defect_type, confidence]
    if any(v < 0 or v > 100 for v in values):
        raise ValueError("All severity inputs must be between 0 and 100")
    score = round(size * .30 + location * .25 + defect_type * .25 + confidence * .20, 2)
    if score >= 80:
        level, action = "Critical", "Reject product and trigger quality inspection"
    elif score >= 60:
        level, action = "High", "Repair or rework recommended"
    elif score >= 40:
        level, action = "Medium", "Manual inspection review required"
    else:
        level, action = "Low", "Generally acceptable; follow normal QC"
    return {"score": score, "level": level, "recommended_action": action}
