"""Configurable Quality-Control Decision Engine.

Decisions: PASS, REVIEW, REWORK, REJECT.
Note: Anomaly scores are not calibrated probabilities and do not measure physical
severity. Uncertain, conflicting, or high-FPR-model predictions route to REVIEW.
"""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from app.core.config import BACKEND_DIR

DecisionType = Literal["PASS", "REVIEW", "REWORK", "REJECT"]

RULES_CONFIG_PATH = BACKEND_DIR / "quality_rules_config.json"


class QualityRulesConfig(BaseModel):
    """Configurable thresholds governing PASS / REVIEW / REWORK / REJECT decisions."""

    review_max_area_pct: float = Field(
        default=1.5,
        ge=0.0,
        le=100.0,
        description="Maximum defect area (%) for small isolated defects routed to REVIEW.",
    )
    rework_max_area_pct: float = Field(
        default=5.0,
        ge=0.0,
        le=100.0,
        description="Maximum defect area (%) routed to REWORK before REJECT.",
    )
    min_defect_pixels_for_auto_reject: int = Field(
        default=250,
        ge=1,
        description="Minimum defective pixels required before REWORK/REJECT is triggered.",
    )
    reject_min_regions: int = Field(
        default=4,
        ge=1,
        description="Multiple distinct regions combined with significant area trigger REJECT.",
    )
    unet_conservative_review: bool = Field(
        default=True,
        description=(
            "Route U-Net detections below rework threshold to REVIEW because U-Net "
            "has an 0.8500 image-level false-positive rate on the test split."
        ),
    )
    tile_unet_min_component_area_px: int = Field(
        default=10,
        ge=0,
        description=(
            "Minimum connected-component area (pixels) retained for Tile U-Net "
            "post-processing to filter isolated noise blobs."
        ),
    )
    metal_nut_unet_noise_tolerance_pct: float = Field(
        default=1.0,
        ge=0.0,
        le=100.0,
        description=(
            "Normal-pixel noise tolerance (%) for Metal Nut U-Net when image_score < "
            "0.50164753 (2x margin over the 0.50% 99.5th-percentile calibration tail)."
        ),
    )


@dataclass(frozen=True)
class QualityDecision:
    decision: DecisionType
    reason: str


_current_rules = QualityRulesConfig()


def get_quality_rules() -> QualityRulesConfig:
    """Return active quality rules, loading persisted JSON overrides if present."""
    global _current_rules
    if RULES_CONFIG_PATH.exists():
        try:
            data = json.loads(RULES_CONFIG_PATH.read_text(encoding="utf-8"))
            _current_rules = QualityRulesConfig(**data)
        except (OSError, ValueError):
            pass
    return _current_rules


def get_min_component_area_px(
    category: str,
    model_name: str,
    rules: QualityRulesConfig | None = None,
) -> int:
    """Return configured minimum connected-component area filter for category/model."""
    if category.strip().lower() == "tile" and model_name.strip().lower() == "unet":
        cfg = rules or get_quality_rules()
        return max(int(cfg.tile_unet_min_component_area_px), 0)
    return 0


def update_quality_rules(new_rules: QualityRulesConfig) -> QualityRulesConfig:
    """Persist and activate updated quality-control rules."""
    global _current_rules
    if new_rules.rework_max_area_pct < new_rules.review_max_area_pct:
        raise ValueError("rework_max_area_pct must be >= review_max_area_pct.")
    _current_rules = new_rules
    RULES_CONFIG_PATH.write_text(
        json.dumps(new_rules.model_dump(), indent=2),
        encoding="utf-8",
    )
    return _current_rules


def get_min_component_area_px(
    category: str,
    model_name: str,
    rules: QualityRulesConfig | None = None,
) -> int:
    """Return configured minimum connected-component area filter for category/model."""
    if category.strip().lower() == "tile" and model_name.strip().lower() == "unet":
        cfg = rules or get_quality_rules()
        return max(int(cfg.tile_unet_min_component_area_px), 0)
    return 0


def evaluate_quality_decision(
    category: str,
    model_name: str,
    anomaly_score: float,
    threshold: float,
    defect_area_px: int,
    defect_area_pct: float,
    region_count: int,
    rules: QualityRulesConfig | None = None,
) -> QualityDecision:
    """Evaluate PASS / REVIEW / REWORK / REJECT from model outputs and configured rules."""
    cfg = rules or get_quality_rules()

    if category.lower() not in {"bottle", "metal_nut", "tile"}:
        return QualityDecision(
            decision="REVIEW",
            reason=f"Unsupported category '{category}' routed to manual review.",
        )

    score_above_threshold = anomaly_score >= threshold
    has_mask_pixels = defect_area_px > 0

    # Metal Nut U-Net (Option A): calibrated image-level threshold (0.50164753) is primary
    if category.lower() == "metal_nut" and model_name.lower() == "unet":
        if score_above_threshold:
            return QualityDecision(
                decision="REJECT",
                reason=(
                    f"Metal Nut U-Net image anomaly score ({anomaly_score:.4f}) meets or "
                    f"exceeds the calibrated threshold ({threshold:.4f}) with "
                    f"{defect_area_px} px ({defect_area_pct:.2f}%) across {region_count} region(s)."
                ),
            )
        if defect_area_pct <= cfg.metal_nut_unet_noise_tolerance_pct:
            if has_mask_pixels:
                return QualityDecision(
                    decision="PASS",
                    reason=(
                        f"Image anomaly score ({anomaly_score:.4f}) is below the calibrated "
                        f"image-level threshold ({threshold:.4f}); pixel responses "
                        f"({defect_area_px} px, {defect_area_pct:.2f}%) are within the "
                        f"validated normal-noise tolerance ({cfg.metal_nut_unet_noise_tolerance_pct:.2f}%)."
                    ),
                )
            return QualityDecision(
                decision="PASS",
                reason="No anomaly score or defective pixel region exceeded the validated threshold.",
            )
        return QualityDecision(
            decision="REVIEW",
            reason=(
                f"Image anomaly score ({anomaly_score:.4f}) is below threshold ({threshold:.4f}), "
                f"but pixel area ({defect_area_pct:.2f}%) exceeds normal-noise tolerance "
                f"({cfg.metal_nut_unet_noise_tolerance_pct:.2f}%); routed for manual review."
            ),
        )

    # PatchCore: calibrated image-level threshold is the primary classification criterion
    if model_name.lower() == "patchcore" and not score_above_threshold:
        if has_mask_pixels:
            return QualityDecision(
                decision="PASS",
                reason=(
                    f"Image anomaly score ({anomaly_score:.4f}) is below the image-level "
                    f"threshold ({threshold:.4f}); minor pixel-level responses ({defect_area_px} px, "
                    f"{defect_area_pct:.2f}%) are within sub-threshold localization noise."
                ),
            )
        return QualityDecision(
            decision="PASS",
            reason="No anomaly score or defective pixel region exceeded the validated threshold.",
        )

    # No anomaly above threshold and no defective pixels
    if not score_above_threshold and not has_mask_pixels:
        return QualityDecision(
            decision="PASS",
            reason="No anomaly score or defective pixel region exceeded the validated threshold.",
        )

    # Conflicting image-level and pixel-level signals -> manual review
    if score_above_threshold != has_mask_pixels:
        return QualityDecision(
            decision="REVIEW",
            reason=(
                "Image-level score and pixel-level mask disagree; routed for manual "
                "inspection to avoid false positives or missed small defects."
            ),
        )

    # Small isolated anomaly or conservative U-Net handling
    if (
        defect_area_px < cfg.min_defect_pixels_for_auto_reject
        or defect_area_pct <= cfg.review_max_area_pct
    ):
        extra = (
            " (U-Net conservative review active due to high image-level FPR)."
            if model_name.lower() == "unet" and cfg.unet_conservative_review
            else ""
        )
        return QualityDecision(
            decision="REVIEW",
            reason=(
                f"Small or isolated anomaly detected ({defect_area_px} px, "
                f"{defect_area_pct:.2f}% across {region_count} region(s)); "
                f"manual verification recommended.{extra}"
            ),
        )

    # Large or multi-region anomaly -> REJECT
    if (
        defect_area_pct > cfg.rework_max_area_pct
        or region_count >= cfg.reject_min_regions
    ):
        return QualityDecision(
            decision="REJECT",
            reason=(
                f"Substantial anomaly coverage ({defect_area_pct:.2f}%, "
                f"{defect_area_px} px across {region_count} region(s)) exceeds "
                f"configured rework limit ({cfg.rework_max_area_pct:.2f}%)."
            ),
        )

    # Moderate anomaly -> REWORK
    return QualityDecision(
        decision="REWORK",
        reason=(
            f"Moderate localized anomaly ({defect_area_pct:.2f}%, "
            f"{defect_area_px} px) within configurable rework range "
            f"({cfg.review_max_area_pct:.2f}% - {cfg.rework_max_area_pct:.2f}%)."
        ),
    )
