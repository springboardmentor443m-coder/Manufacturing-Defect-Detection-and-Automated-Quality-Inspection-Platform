"""
backend/app/quality/decision.py
Phase 6 Part 2: YAML-configurable Quality Decision Engine.

Decision flow:
  1. Base candidate from Phase 5 frozen models:
       - PatchCore flags -> FAIL candidate
       - U-Net only flags -> REVIEW candidate
       - Neither flags -> PASS candidate
  2. Severity action mapping for FAIL candidates:
       - Critical (80-100) -> REJECT (+ alert + trigger workflow)
       - High (60-79)      -> REWORK
       - Medium (40-59)    -> REVIEW
       - Low (0-39)        -> PASS (ACCEPT WITH NOTE)
  3. Independent review triggers (NOT severity):
       - out_of_domain warning
       - borderline PatchCore score (passes within configured margin below threshold)
       - models disagree (PatchCore flag != U-Net flag)
       - defect touches image border margin
       - defect type unknown (when a defect is detected without a label)
     Any active trigger routes final_decision -> REVIEW regardless of severity.
"""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
import yaml

from app.quality.severity import score_inspection_severity

CONFIG_PATH = Path(__file__).resolve().parent / "decision_config.yaml"


def load_decision_config(path: Optional[Path] = None) -> Dict[str, Any]:
    target = path or CONFIG_PATH
    with open(target, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def validate_decision_config(cfg: Dict[str, Any]) -> None:
    mode = cfg.get("severity_mode")
    if mode not in ("guide_mode", "pdf_mode"):
        raise ValueError(f"severity_mode must be 'guide_mode' or 'pdf_mode', got {mode!r}")

    gw = cfg.get("guide_weights", {})
    gw_sum = sum(float(gw.get(k, 0.0)) for k in ("size", "location", "defect_type"))
    if abs(gw_sum - 1.0) > 1e-3:
        raise ValueError(f"guide_weights must sum to 1.0, got {gw_sum:.4f}")

    pw = cfg.get("pdf_weights", {})
    pw_sum = sum(float(pw.get(k, 0.0)) for k in ("size", "location", "defect_type", "confidence"))
    if abs(pw_sum - 1.0) > 1e-3:
        raise ValueError(f"pdf_weights must sum to 1.0, got {pw_sum:.4f}")

    curve = cfg.get("size_curve", [])
    if len(curve) < 2:
        raise ValueError("size_curve must contain at least 2 points")
    prev_x, prev_y = -1.0, -1.0
    for pt in curve:
        x, y = float(pt[0]), float(pt[1])
        if x < prev_x or y < prev_y or y < 0.0 or y > 100.0:
            raise ValueError(f"size_curve must be monotonically non-decreasing in [0, 100]: {curve}")
        prev_x, prev_y = x, y

    levels = cfg.get("severity_levels", {})
    c_min = float(levels.get("critical_min", 80.0))
    h_min = float(levels.get("high_min", 60.0))
    m_min = float(levels.get("medium_min", 40.0))
    if not (0.0 <= m_min < h_min < c_min <= 100.0):
        raise ValueError("severity_levels must satisfy 0 <= medium_min < high_min < critical_min <= 100")

    margin = float(cfg.get("review_triggers", {}).get("patchcore_borderline_margin", 4.0))
    if margin < 0.0:
        raise ValueError("patchcore_borderline_margin must be >= 0")


def save_decision_config(cfg: Dict[str, Any], path: Optional[Path] = None) -> Dict[str, Any]:
    validate_decision_config(cfg)
    target = path or CONFIG_PATH
    with open(target, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    return cfg


def evaluate_quality_decision(
    ml_data: Dict[str, Any],
    defect_type_label: Optional[str] = None,
    cfg: Optional[Dict[str, Any]] = None,
    mode_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluate full Phase 6 severity and final quality decision from Phase 5 ML outputs.
    """
    active_cfg = cfg if cfg is not None else load_decision_config()
    sev = score_inspection_severity(
        ml_data=ml_data,
        defect_type_label=defect_type_label,
        cfg=active_cfg,
        mode_override=mode_override,
    )

    pc_score = float(ml_data.get("patchcore_score", 0.0))
    pc_thr = float(ml_data.get("patchcore_threshold", 41.9223))
    pc_flag = bool(ml_data.get("patchcore_flag", False))
    unet_flag = bool(ml_data.get("unet_flag", False))
    unet_prob = float(ml_data.get("unet_max_prob", 0.0))
    ood = bool(ml_data.get("out_of_domain", False))

    triggers_cfg = active_cfg.get("review_triggers", {})
    active_triggers: List[str] = []
    reasons: List[str] = []

    # 1. Base model decision
    if pc_flag:
        base_candidate = "FAIL"
        reasons.append(f"PatchCore anomaly score {pc_score:.2f} exceeded threshold {pc_thr:.2f}.")
    elif unet_flag:
        base_candidate = "REVIEW"
        reasons.append(
            f"U-Net detected candidate defect ({ml_data.get('mask_area_px', 0)} px, max prob {unet_prob:.3f}) "
            f"while PatchCore stayed below threshold ({pc_score:.2f} < {pc_thr:.2f})."
        )
    else:
        base_candidate = "PASS"
        reasons.append(
            f"Both PatchCore ({pc_score:.2f} < {pc_thr:.2f}) and U-Net (max interior prob {unet_prob:.3f}) passed."
        )

    # 2. Severity action for FAIL candidates (and base action for PASS/REVIEW)
    sev_level = sev["severity_level"]
    sev_score = sev["severity_score"]

    if base_candidate == "FAIL":
        if sev_level == "Critical":
            final_decision = "REJECT"
            recommended_action = (
                "REJECT IMMEDIATELY: Quarantine bottle, raise line alert, and trigger containment inspection workflow."
            )
            reasons.append(f"Severity {sev_score:.2f} ({sev_level}) mandates rejection and alert.")
        elif sev_level == "High":
            final_decision = "REWORK"
            recommended_action = "REWORK RECOMMENDED: Route bottle to secondary inspection / cleaning or rework station."
            reasons.append(f"Severity {sev_score:.2f} ({sev_level}) maps to rework.")
        elif sev_level == "Medium":
            final_decision = "REVIEW"
            recommended_action = "MANUAL REVIEW: Medium-severity anomaly requires operator verification before disposition."
            reasons.append(f"Severity {sev_score:.2f} ({sev_level}) requires manual operator review.")
        else:  # Low
            final_decision = "PASS"
            recommended_action = "ACCEPT WITH NOTE: Low-severity detection cleared with logged engineering note."
            reasons.append(f"Severity {sev_score:.2f} ({sev_level}) qualifies for accept-with-note.")
    elif base_candidate == "REVIEW":
        final_decision = "REVIEW"
        recommended_action = "MANUAL REVIEW: Confirm or override model disagreement in the review queue."
    else:
        final_decision = "PASS"
        recommended_action = "PASS: Cleared for normal production progression."

    # 3. Independent Review Triggers (override decision to REVIEW regardless of severity)
    if triggers_cfg.get("out_of_domain", True) and ood:
        active_triggers.append("out_of_domain")
        reasons.append(
            ml_data.get("out_of_domain_warning")
            or f"Out-of-domain warning: PatchCore score {pc_score:.2f} is outside validated range."
        )

    margin = float(triggers_cfg.get("patchcore_borderline_margin", 4.0))
    if (not pc_flag) and (pc_thr - pc_score <= margin):
        active_triggers.append("borderline_patchcore")
        reasons.append(
            f"Borderline PatchCore score ({pc_score:.2f}) within {margin:.1f} below threshold ({pc_thr:.2f})."
        )

    if triggers_cfg.get("models_disagree", True) and (pc_flag != unet_flag):
        active_triggers.append("models_disagree")
        reasons.append(
            f"Models disagree: PatchCore={'FLAG' if pc_flag else 'PASS'}, U-Net={'FLAG' if unet_flag else 'PASS'}."
        )

    if triggers_cfg.get("border_touching", True) and sev["border_touching"]:
        active_triggers.append("border_touching")
        reasons.append("Detected defect component touches the active 4 px image boundary.")

    if triggers_cfg.get("type_unknown", True) and sev["type_unknown"]:
        active_triggers.append("type_unknown")
        reasons.append("Defect type label not provided (assigned default 'type unknown' score).")

    if active_triggers:
        final_decision = "REVIEW"
        recommended_action = (
            f"MANUAL REVIEW REQUIRED ({', '.join(active_triggers)}): Operator confirmation/override with mandatory comment."
        )

    return {
        "final_decision": final_decision,
        "base_candidate": base_candidate,
        "severity_score": sev_score,
        "severity_level": sev_level,
        "severity_mode": sev["severity_mode"],
        "sub_scores": sev["sub_scores"],
        "resolved_defect_type": sev["resolved_defect_type"],
        "type_unknown": sev["type_unknown"],
        "border_touching": sev["border_touching"],
        "dominant_zone": sev["dominant_zone"],
        "components": sev["components"],
        "review_triggers": active_triggers,
        "reasons": reasons,
        "recommended_action": recommended_action,
        "config_version": str(active_cfg.get("config_version", "1.0.0")),
        "decided_at": datetime.now(timezone.utc).isoformat(),
    }
