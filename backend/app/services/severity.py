"""Severity Scoring Framework (Module 5), implemented exactly as specified in the project brief.

    Severity = Size × 30% + Location × 25% + Defect type × 25% + Confidence × 20%

    Critical 80–100 · High 60–79 · Medium 40–59 · Low 0–39
    Confidence < 70 → requires manual review

Each sub-score is 0–100. How each one is derived is documented next to its function
so the result can always be explained to a quality engineer.
"""

from __future__ import annotations

import math

WEIGHTS = {"size": 0.30, "location": 0.25, "type": 0.25, "confidence": 0.20}
LEVELS = [(80, "critical"), (60, "high"), (40, "medium"), (0, "low")]
REVIEW_CONFIDENCE = 70.0

LEVEL_ACTIONS = {
    "critical": "Reject product and trigger quality inspection workflow",
    "high": "Repair or rework recommended",
    "medium": "Inspection review required",
    "low": "Minor cosmetic defect; product generally acceptable",
}

# ---------- Defect type seriousness (25%) ----------
# How serious each MVTec AD defect type is for the product's function/safety.
# Structural/functional (missing, broken, cut, crack, wrong part) score high;
# cosmetic surface marks (colour, light scratch, stroke) score low.
TYPE_SEVERITY: dict[str, int] = {
    # structural / missing / wrong part
    "missing_cable": 100, "missing_wire": 100, "cable_swap": 100, "pill_type": 95, "misplaced": 95,
    "broken_large": 95, "broken_teeth": 90, "crack": 90, "cut_lead": 90, "cut_inner_insulation": 90,
    "combined": 90, "split_teeth": 85, "damaged_case": 85, "manipulated_front": 85, "hole": 80,
    "cut": 80, "flip": 80, "broken": 80, "metal_contamination": 80, "squeeze": 75, "broken_small": 75,
    "bent_lead": 75, "cut_outer_insulation": 75, "bent": 70, "bent_wire": 70, "thread_side": 70,
    "thread_top": 70, "squeezed_teeth": 70, "poke_insulation": 70, "defective": 70,
    # contamination / process faults
    "contamination": 65, "poke": 60, "glue": 55, "glue_strip": 55, "scratch_neck": 55, "faulty_imprint": 55,
    "thread": 55, "fold": 50, "fabric_border": 50, "oil": 50, "liquid": 50, "scratch_head": 50,
    "fabric_interior": 45, "scratch": 45, "rough": 40, "print": 40,
    # cosmetic
    "color": 35, "gray_stroke": 30,
}
DEFAULT_TYPE_SEVERITY = 60


def type_score(defect_type: str | None) -> float:
    if not defect_type:
        return float(DEFAULT_TYPE_SEVERITY)
    return float(TYPE_SEVERITY.get(defect_type, DEFAULT_TYPE_SEVERITY))


# ---------- Defect size (30%) ----------
# Area of all localised regions as a fraction of the image, on a log scale because
# perceived/functional impact grows roughly with the order of magnitude of the area:
#   0.05 % → 10 · 0.5 % → 40 · 2 % → 65 · 8 % → 90 · ≥15 % → 100
_SIZE_POINTS = [(-3.3, 10.0), (-2.3, 40.0), (-1.7, 65.0), (-1.1, 90.0), (-0.82, 100.0)]


def size_score(area_fraction: float) -> float:
    if area_fraction <= 0:
        return 5.0
    x = math.log10(area_fraction)
    if x <= _SIZE_POINTS[0][0]:
        return _SIZE_POINTS[0][1]
    for (x0, y0), (x1, y1) in zip(_SIZE_POINTS, _SIZE_POINTS[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return 100.0


# ---------- Defect location (25%) ----------
# Where on the part the defect sits. Each product has a "critical zone" profile:
#   centre    – functional/printed area in the middle (pill imprint, capsule body, transistor die, screw shank)
#   periphery – rims, edges and outer features (bottle rim, metal-nut flanks, zipper teeth borders, toothbrush bristle tips)
#   uniform   – textures where the whole surface is equally visible (carpet, grid, leather, tile, wood)
LOCATION_PROFILE: dict[str, str] = {
    "bottle": "periphery", "cable": "centre", "capsule": "centre", "hazelnut": "centre",
    "metal_nut": "periphery", "pill": "centre", "screw": "centre", "toothbrush": "periphery",
    "transistor": "centre", "zipper": "centre",
    "carpet": "uniform", "grid": "uniform", "leather": "uniform", "tile": "uniform", "wood": "uniform",
}


def location_score(category: str, regions: list[dict]) -> tuple[float, str]:
    profile = LOCATION_PROFILE.get(category, "uniform")
    if not regions:
        return 50.0, profile
    r = max(regions, key=lambda g: g.get("peak", 0))
    cx, cy = r["x"] + r["w"] / 2, r["y"] + r["h"] / 2
    d = min(1.0, math.hypot(cx - 0.5, cy - 0.5) / 0.5)  # 0 at centre → 1 at edge midpoints
    if profile == "centre":
        score = 95 - 55 * d
    elif profile == "periphery":
        score = 40 + 55 * d
    else:
        score = 60.0
    # Defects spanning several separate regions affect more of the part.
    score += min(10, 3 * (len(regions) - 1))
    return float(min(100.0, max(0.0, score))), profile


# ---------- Confidence (20%) ----------
def detection_certainty(normalized_score: float) -> float:
    """How clearly the anomaly score exceeds the decision threshold (50) → 0–1."""
    return 1.0 / (1.0 + math.exp(-(normalized_score - 50.0) / 6.0))


def confidence_score(normalized_score: float, type_probability: float | None) -> float:
    """Geometric mean of detection certainty and defect-type probability (0–100).

    A clear anomaly with an unambiguous type → high confidence; a borderline score or a
    type the classifier is unsure about → low confidence → manual review (< 70).
    """
    det = detection_certainty(normalized_score)
    p = type_probability if type_probability is not None else 0.5
    return 100.0 * math.sqrt(det * p)


def level_for(score: float) -> str:
    for lo, name in LEVELS:
        if score >= lo:
            return name
    return "low"


def assess(category: str, normalized_score: float, regions: list[dict],
           defect_type: str | None, type_probability: float | None, area: float | None = None) -> dict:
    """`area` = calibrated true-defect area if available; defaults to the raw heatmap-region area."""
    if area is None:
        area = sum(r.get("area", 0.0) for r in regions)
    s_size = size_score(area)
    s_loc, profile = location_score(category, regions)
    s_type = type_score(defect_type)
    s_conf = confidence_score(normalized_score, type_probability)
    total = (WEIGHTS["size"] * s_size + WEIGHTS["location"] * s_loc
             + WEIGHTS["type"] * s_type + WEIGHTS["confidence"] * s_conf)
    level = level_for(total)
    return {
        "size_score": round(s_size, 1),
        "location_score": round(s_loc, 1),
        "type_score": round(s_type, 1),
        "confidence_score": round(s_conf, 1),
        "severity_score": round(total, 1),
        "severity_level": level,
        "needs_review": s_conf < REVIEW_CONFIDENCE,
        "location_profile": profile,
        "defect_area": round(area, 5),
    }
