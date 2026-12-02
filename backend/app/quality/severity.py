"""
backend/app/quality/severity.py
Phase 6 Part 1: Deterministic, configurable severity scoring for bottle inspections.

Sub-scores (each 0-100):
  1. Size: defect area as % of bottle region (or full image if bottle_region_fraction=1.0),
     mapped with a strictly monotonic piecewise-linear curve.
  2. Location: overlap of the defect bounding box / pixel region with explicit bottle
     critical zones (concentric radial rings centered on 256x256, since MVTec AD
     defines no factory critical zones — documented as an explicit assumption).
  3. Defect type: lookup from user-entered ground-truth/operator defect type label;
     if absent, uses `unknown_default` and sets `type_unknown = True` (never guesses).
  4. Confidence (pdf_mode ONLY): PatchCore anomaly score normalized linearly against
     validation score bounds [19.8965, 67.2049] and clipped to [0, 100].

Modes:
  - guide_mode (default): 0.40 * Size + 0.30 * Location + 0.30 * DefectType
  - pdf_mode:             0.30 * Size + 0.25 * Location + 0.25 * DefectType + 0.20 * Confidence
"""

from typing import Any, Dict, List, Optional, Tuple
import math


def compute_size_score(
    area_px: int,
    image_width: int,
    image_height: int,
    size_curve: List[List[float]],
    bottle_region_fraction: float = 1.0,
) -> Tuple[float, float]:
    """
    Compute Size sub-score (0-100) using piecewise-linear interpolation over
    defect area percentage of the bottle region.
    Returns (size_score, effective_area_percent).
    """
    if area_px <= 0 or image_width <= 0 or image_height <= 0:
        return 0.0, 0.0

    region_px = float(image_width * image_height) * max(min(float(bottle_region_fraction), 1.0), 0.05)
    area_pct = (float(area_px) / region_px) * 100.0

    pts = sorted([(float(x), float(y)) for x, y in size_curve], key=lambda p: p[0])
    if not pts:
        return min(100.0, area_pct * 5.0), round(area_pct, 4)

    if area_pct <= pts[0][0]:
        return pts[0][1], round(area_pct, 4)
    if area_pct >= pts[-1][0]:
        return pts[-1][1], round(area_pct, 4)

    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        if x0 <= area_pct <= x1:
            if x1 == x0:
                return y1, round(area_pct, 4)
            t = (area_pct - x0) / (x1 - x0)
            score = y0 + t * (y1 - y0)
            return round(max(0.0, min(100.0, score)), 4), round(area_pct, 4)

    return pts[-1][1], round(area_pct, 4)


def compute_location_score(
    bounding_box: Optional[Dict[str, int]],
    centroid: Optional[Dict[str, float]],
    critical_zones_cfg: Dict[str, Any],
    image_width: int = 256,
    image_height: int = 256,
) -> Tuple[float, str, Dict[str, float]]:
    """
    Score defect location (0-100) by sampling radial zone overlap across the component
    bounding box (or centroid if bbox is missing).
    Returns (location_score, dominant_zone_name, zone_overlap_fractions).
    """
    zones = critical_zones_cfg.get("zones", [])
    if not zones:
        return 50.0, "unspecified", {}

    cx_ref = float(critical_zones_cfg.get("center_x", image_width / 2.0))
    cy_ref = float(critical_zones_cfg.get("center_y", image_height / 2.0))

    def _zone_for_radius(r: float) -> Dict[str, Any]:
        for z in zones:
            if float(z["r_min"]) <= r < float(z["r_max"]):
                return z
        return zones[-1]

    if bounding_box is not None:
        xmin = max(0, int(bounding_box.get("xmin", 0)))
        ymin = max(0, int(bounding_box.get("ymin", 0)))
        xmax = min(image_width - 1, int(bounding_box.get("xmax", xmin)))
        ymax = min(image_height - 1, int(bounding_box.get("ymax", ymin)))
        if xmax < xmin:
            xmax = xmin
        if ymax < ymin:
            ymax = ymin

        # Stride keeps sampling fast even for large boxes while staying deterministic
        step_x = max(1, (xmax - xmin + 1) // 32)
        step_y = max(1, (ymax - ymin + 1) // 32)

        zone_counts: Dict[str, int] = {z["name"]: 0 for z in zones}
        total_pts = 0
        score_sum = 0.0
        for y in range(ymin, ymax + 1, step_y):
            dy2 = (float(y) - cy_ref) ** 2
            for x in range(xmin, xmax + 1, step_x):
                r = math.sqrt((float(x) - cx_ref) ** 2 + dy2)
                z = _zone_for_radius(r)
                zone_counts[z["name"]] = zone_counts.get(z["name"], 0) + 1
                score_sum += float(z["score"])
                total_pts += 1

        if total_pts > 0:
            overlaps = {k: round(v / total_pts, 4) for k, v in zone_counts.items() if v > 0}
            dominant = max(zone_counts.items(), key=lambda kv: kv[1])[0]
            return round(score_sum / total_pts, 4), dominant, overlaps

    if centroid is not None:
        cx = float(centroid.get("x", cx_ref))
        cy = float(centroid.get("y", cy_ref))
        r = math.sqrt((cx - cx_ref) ** 2 + (cy - cy_ref) ** 2)
        z = _zone_for_radius(r)
        return float(z["score"]), str(z["name"]), {str(z["name"]): 1.0}

    return 0.0, "none", {}


def compute_defect_type_score(
    defect_type_label: Optional[str],
    defect_type_scores: Dict[str, float],
) -> Tuple[float, str, bool]:
    """
    Look up defect type score from user-provided label.
    Does NOT invent a classifier: returns ("type unknown", unknown_default, True) if absent/unknown.
    """
    unknown_score = float(defect_type_scores.get("unknown_default", 60.0))
    if not defect_type_label:
        return unknown_score, "type unknown", True

    key = defect_type_label.strip().lower()
    if key in ("", "none", "unknown", "type unknown", "good", "normal"):
        return unknown_score, "type unknown", True

    if key in defect_type_scores:
        return float(defect_type_scores[key]), key, False

    return unknown_score, f"type unknown ({key})", True


def compute_confidence_score(
    patchcore_score: Optional[float],
    norm_cfg: Dict[str, Any],
) -> float:
    """
    Normalize PatchCore anomaly distance against validation bounds [val_min, val_max],
    clipped to [0, 100]. Used ONLY in `pdf_mode`.
    """
    if patchcore_score is None:
        return 0.0
    v_min = float(norm_cfg.get("patchcore_val_min", 19.8965))
    v_max = float(norm_cfg.get("patchcore_val_max", 67.2049))
    if v_max <= v_min:
        return 50.0
    scaled = ((float(patchcore_score) - v_min) / (v_max - v_min)) * 100.0
    return round(max(0.0, min(100.0, scaled)), 4)


def combine_subscores(
    size_score: float,
    location_score: float,
    defect_type_score: float,
    confidence_score: Optional[float],
    mode: str,
    cfg: Dict[str, Any],
) -> float:
    """Compute final weighted severity score in [0, 100] under `guide_mode` or `pdf_mode`."""
    if mode == "pdf_mode":
        w = cfg.get("pdf_weights", {"size": 0.30, "location": 0.25, "defect_type": 0.25, "confidence": 0.20})
        conf = float(confidence_score or 0.0)
        total = (
            float(w["size"]) * size_score
            + float(w["location"]) * location_score
            + float(w["defect_type"]) * defect_type_score
            + float(w["confidence"]) * conf
        )
    else:
        w = cfg.get("guide_weights", {"size": 0.40, "location": 0.30, "defect_type": 0.30})
        total = (
            float(w["size"]) * size_score
            + float(w["location"]) * location_score
            + float(w["defect_type"]) * defect_type_score
        )
    return round(max(0.0, min(100.0, total)), 2)


def classify_severity_level(score: float, levels_cfg: Dict[str, Any]) -> str:
    """Map numeric severity score (0-100) to Critical / High / Medium / Low."""
    if score >= float(levels_cfg.get("critical_min", 80.0)):
        return "Critical"
    if score >= float(levels_cfg.get("high_min", 60.0)):
        return "High"
    if score >= float(levels_cfg.get("medium_min", 40.0)):
        return "Medium"
    return "Low"


def is_component_border_touching(
    bounding_box: Optional[Dict[str, int]],
    margin_px: int = 4,
    image_width: int = 256,
    image_height: int = 256,
) -> bool:
    """Check if component bounding box touches the active interior border margin."""
    if not bounding_box:
        return False
    xmin = int(bounding_box.get("xmin", margin_px + 1))
    ymin = int(bounding_box.get("ymin", margin_px + 1))
    xmax = int(bounding_box.get("xmax", image_width - margin_px - 2))
    ymax = int(bounding_box.get("ymax", image_height - margin_px - 2))
    return (
        xmin <= margin_px
        or ymin <= margin_px
        or xmax >= (image_width - margin_px - 1)
        or ymax >= (image_height - margin_px - 1)
    )


def score_inspection_severity(
    ml_data: Dict[str, Any],
    defect_type_label: Optional[str],
    cfg: Dict[str, Any],
    mode_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Score all detected components and aggregate inspection-level severity (max component score).
    When no mask components exist:
      - If PatchCore flagged an anomaly, compute an image-level fallback component score
        using minimal size (0), center body location fallback, defect type, and confidence.
      - If neither model flagged (clean PASS), all severity scores are 0.0 (Low).
    """
    mode = mode_override or str(cfg.get("severity_mode", "guide_mode"))
    proc_res = ml_data.get("processed_resolution") or {"width": 256, "height": 256}
    img_w = int(proc_res.get("width", 256))
    img_h = int(proc_res.get("height", 256))

    pc_score = ml_data.get("patchcore_score")
    pc_flag = bool(ml_data.get("patchcore_flag", False))
    unet_flag = bool(ml_data.get("unet_flag", False))
    components_in = ml_data.get("components") or []

    confidence_sub = (
        compute_confidence_score(pc_score, cfg.get("confidence_normalization", {}))
        if mode == "pdf_mode"
        else None
    )
    type_sub, resolved_type, type_unknown = compute_defect_type_score(
        defect_type_label, cfg.get("defect_type_scores", {})
    )
    levels_cfg = cfg.get("severity_levels", {})
    border_margin = int(cfg.get("review_triggers", {}).get("border_margin_px", 4))
    bottle_frac = float(cfg.get("bottle_region_fraction", 1.0))

    # Clean normal bottle (no components & no anomaly flags)
    if not components_in and not pc_flag and not unet_flag:
        return {
            "severity_mode": mode,
            "severity_score": 0.0,
            "severity_level": "Low",
            "sub_scores": {
                "size": 0.0,
                "location": 0.0,
                "defect_type": 0.0,
                "confidence": round(confidence_sub, 2) if confidence_sub is not None else None,
            },
            "resolved_defect_type": "none",
            "type_unknown": False,
            "border_touching": False,
            "dominant_zone": "none",
            "components": [],
        }

    scored_components: List[Dict[str, Any]] = []
    if components_in:
        for idx, comp in enumerate(components_in):
            area_px = int(comp.get("area_px", 0))
            bbox = comp.get("bounding_box")
            cent = comp.get("centroid")
            size_sub, eff_area_pct = compute_size_score(
                area_px, img_w, img_h, cfg.get("size_curve", []), bottle_frac
            )
            loc_sub, dom_zone, overlaps = compute_location_score(
                bbox, cent, cfg.get("critical_zones", {}), img_w, img_h
            )
            comp_score = combine_subscores(
                size_sub, loc_sub, type_sub, confidence_sub, mode, cfg
            )
            comp_level = classify_severity_level(comp_score, levels_cfg)
            touches_border = is_component_border_touching(bbox, border_margin, img_w, img_h)

            scored_components.append({
                "component_index": idx,
                "area_px": area_px,
                "area_percent": round(eff_area_pct, 4),
                "bounding_box": bbox,
                "centroid": cent,
                "max_prob": comp.get("max_prob", ml_data.get("unet_max_prob", 0.0)),
                "dominant_zone": dom_zone,
                "zone_overlaps": overlaps,
                "border_touching": touches_border,
                "sub_scores": {
                    "size": round(size_sub, 2),
                    "location": round(loc_sub, 2),
                    "defect_type": round(type_sub, 2),
                    "confidence": round(confidence_sub, 2) if confidence_sub is not None else None,
                },
                "severity_score": comp_score,
                "severity_level": comp_level,
            })
    else:
        # PatchCore-only anomaly with empty U-Net mask: fallback image-level component
        loc_sub = float(
            next(
                (z["score"] for z in cfg.get("critical_zones", {}).get("zones", []) if z["name"] == "bottle_body"),
                70.0,
            )
        )
        comp_score = combine_subscores(0.0, loc_sub, type_sub, confidence_sub, mode, cfg)
        scored_components.append({
            "component_index": 0,
            "area_px": 0,
            "area_percent": 0.0,
            "bounding_box": None,
            "centroid": None,
            "max_prob": ml_data.get("unet_max_prob", 0.0),
            "dominant_zone": "bottle_body (fallback)",
            "zone_overlaps": {},
            "border_touching": False,
            "sub_scores": {
                "size": 0.0,
                "location": round(loc_sub, 2),
                "defect_type": round(type_sub, 2),
                "confidence": round(confidence_sub, 2) if confidence_sub is not None else None,
            },
            "severity_score": comp_score,
            "severity_level": classify_severity_level(comp_score, levels_cfg),
        })

    # Overall inspection severity = highest component severity score
    top_comp = max(scored_components, key=lambda c: c["severity_score"])
    any_border_touching = any(c["border_touching"] for c in scored_components)

    return {
        "severity_mode": mode,
        "severity_score": top_comp["severity_score"],
        "severity_level": top_comp["severity_level"],
        "sub_scores": top_comp["sub_scores"],
        "resolved_defect_type": resolved_type,
        "type_unknown": type_unknown,
        "border_touching": any_border_touching,
        "dominant_zone": top_comp["dominant_zone"],
        "components": scored_components,
    }
