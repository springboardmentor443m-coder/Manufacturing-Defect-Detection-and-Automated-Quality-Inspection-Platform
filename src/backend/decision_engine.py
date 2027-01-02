import json
from pathlib import Path
from typing import Any, Dict, List


def _clip(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, float(value)))


def piecewise_linear_risk(
    value: float,
    low: float,
    threshold: float,
    high: float
) -> float:
    """
    Map a raw metric onto a normalized defect risk index in [0.0, 1.0]:
      - value <= low       -> 0.0 (normal reference)
      - value == threshold -> 0.5 (validation decision boundary)
      - value >= high      -> 1.0 (strong defect reference)
    """
    value = float(value)
    if value <= threshold:
        span = max(threshold - low, 1e-8)
        return 0.5 * _clip((value - low) / span, 0.0, 1.0)

    span = max(high - threshold, 1e-8)
    return 0.5 + 0.5 * _clip((value - threshold) / span, 0.0, 1.0)


class CombinedDecisionEngine:
    """
    Validation-calibrated decision engine combining:
      1. ResNet18 (GOOD / DEFECTIVE classification)
      2. SegFormer-B2 (defect segmentation)
      3. PatchCore ResNet18 (anomaly detection - raw feature distance, not probability)

    Never directly averages raw outputs. Normalizes each model's output into a
    common [0, 1] defect risk index anchored on validation statistics, combines
    them using excess-AUC weights, and emits GOOD, DEFECTIVE, or REVIEW REQUIRED.
    """

    def __init__(self, project_root=None, config_path=None):
        self.root = Path(
            project_root
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )
        self.config_path = Path(
            config_path
            if config_path is not None
            else self.root / "configs" / "combined_inspection_config.json"
        )

        if not self.config_path.exists():
            raise FileNotFoundError(
                f"Combined inspection config not found: {self.config_path}"
            )

        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

    def _get_category_config(self, category: str) -> Dict[str, Any]:
        cat = category.lower().strip()
        if cat not in self.config["categories"]:
            raise ValueError(
                f"Unsupported category '{category}'. "
                f"Available: {list(self.config['categories'].keys())}"
            )
        return self.config["categories"][cat]

    def evaluate(
        self,
        category: str,
        classification_result: Dict[str, Any],
        segmentation_result: Dict[str, Any],
        patchcore_result: Dict[str, Any],
    ) -> Dict[str, Any]:
        cat = category.lower().strip()
        cat_cfg = self._get_category_config(cat)
        policy = self.config["decision_policy"]
        weights = cat_cfg["weights"]
        m_cfg = cat_cfg["models"]

        # --------------------------------------------------
        # 1. RESNET18 CLASSIFICATION
        # --------------------------------------------------
        class_probs = classification_result.get("class_probabilities", {})
        if "defective" in class_probs:
            p_defective = float(class_probs["defective"]) / 100.0
        elif classification_result.get("prediction") == "defective":
            p_defective = float(classification_result["confidence"]) / 100.0
        else:
            p_defective = 1.0 - float(classification_result["confidence"]) / 100.0

        p_defective = _clip(p_defective, 0.0, 1.0)
        p_good = round(1.0 - p_defective, 6)

        rn_cfg = m_cfg["resnet18"]
        r_rn = piecewise_linear_risk(
            p_defective,
            rn_cfg["low"],
            rn_cfg["threshold"],
            rn_cfg["high"],
        )
        v_rn = "DEFECTIVE" if p_defective >= rn_cfg["threshold"] else "GOOD"

        # --------------------------------------------------
        # 2. SEGFORMER-B2 SEGMENTATION
        # --------------------------------------------------
        defect_pct = float(segmentation_result["defect_pixel_percentage"])
        sg_cfg = m_cfg["segformer_b2"]
        r_sg = piecewise_linear_risk(
            defect_pct,
            sg_cfg["low"],
            sg_cfg["threshold"],
            sg_cfg["high"],
        )
        v_sg = "DEFECTIVE" if defect_pct >= sg_cfg["threshold"] else "GOOD"

        # --------------------------------------------------
        # 3. PATCHCORE RESNET18 ANOMALY DETECTION
        # --------------------------------------------------
        anomaly_score = float(patchcore_result["anomaly_score"])
        pc_cfg = m_cfg["patchcore_resnet18"]
        r_pc = piecewise_linear_risk(
            anomaly_score,
            pc_cfg["low"],
            pc_cfg["threshold"],
            pc_cfg["high"],
        )
        v_pc = "DEFECTIVE" if anomaly_score >= pc_cfg["threshold"] else "GOOD"

        # --------------------------------------------------
        # WEIGHTED CALIBRATED RISK & FINAL SCORE (0-100%)
        # --------------------------------------------------
        w_rn = float(weights["resnet18"])
        w_sg = float(weights["segformer_b2"])
        w_pc = float(weights["patchcore_resnet18"])

        risk_rn_contrib = w_rn * r_rn
        risk_sg_contrib = w_sg * r_sg
        risk_pc_contrib = w_pc * r_pc

        defect_risk = _clip(
            risk_rn_contrib + risk_sg_contrib + risk_pc_contrib,
            0.0,
            1.0,
        )
        final_score = round(_clip((1.0 - defect_risk) * 100.0, 0.0, 100.0), 2)

        # --------------------------------------------------
        # AGREEMENT & THREE-WAY DECISION POLICY
        # --------------------------------------------------
        model_verdicts = {
            "resnet18": v_rn,
            "segformer_b2": v_sg,
            "patchcore_resnet18": v_pc,
        }

        primary_models: List[str] = [
            name for name in ("resnet18", "patchcore_resnet18", "segformer_b2")
            if m_cfg[name].get("is_primary_consensus", True)
        ]
        primary_votes = {name: model_verdicts[name] for name in primary_models}

        primary_agree = len(set(primary_votes.values())) == 1
        all_agree = len(set(model_verdicts.values())) == 1

        good_min = float(policy["good_score_min"])
        def_max = float(policy["defective_score_max"])
        uncertain_band = def_max <= final_score <= good_min

        reasons: List[str] = []
        dissenting: List[str] = []

        if not primary_agree:
            def_voters = [k for k, v in primary_votes.items() if v == "DEFECTIVE"]
            good_voters = [k for k, v in primary_votes.items() if v == "GOOD"]
            dissenting = def_voters if len(def_voters) <= len(good_voters) else good_voters
            reasons.append(
                "Primary models disagree: "
                + ", ".join(f"{_pretty_name(k)}={v}" for k, v in primary_votes.items())
                + "."
            )

        if uncertain_band:
            reasons.append(
                f"Composite inspection score ({final_score:.2f}%) falls inside the "
                f"uncertain review band ({def_max:.0f}%–{good_min:.0f}%)."
            )

        if not primary_agree or uncertain_band:
            final_status = "REVIEW REQUIRED"
        elif final_score < def_max:
            final_status = "DEFECTIVE"
        else:
            final_status = "GOOD"

        explanation = self._build_explanation(
            category=cat,
            final_status=final_status,
            final_score=final_score,
            p_defective=p_defective,
            clf_pred=classification_result["prediction"],
            clf_conf=float(classification_result["confidence"]),
            v_rn=v_rn,
            rn_thr=rn_cfg["threshold"],
            defect_pct=defect_pct,
            v_sg=v_sg,
            sg_thr=sg_cfg["threshold"],
            sg_primary=bool(sg_cfg["is_primary_consensus"]),
            anomaly_score=anomaly_score,
            v_pc=v_pc,
            pc_thr=pc_cfg["threshold"],
            all_agree=all_agree,
            reasons=reasons,
        )

        return {
            "category": cat,
            "final_status": final_status,
            "final_score": final_score,
            "defect_risk_index": round(defect_risk, 4),
            "score_label": self.config["score_interpretation"],
            "explanation": explanation,
            "agreement": {
                "primary_models": primary_models,
                "primary_models_agree": primary_agree,
                "all_models_agree": all_agree,
                "dissenting_models": dissenting,
                "uncertain_score_band": uncertain_band,
                "review_reasons": reasons,
            },
            "models": {
                "resnet18": {
                    "model": "resnet18",
                    "prediction": classification_result["prediction"],
                    "confidence": round(float(classification_result["confidence"]), 2),
                    "defective_probability": round(p_defective * 100.0, 2),
                    "good_probability": round(p_good * 100.0, 2),
                    "class_probabilities": class_probs,
                    "verdict": v_rn,
                    "threshold": rn_cfg["threshold"],
                    "normalized_risk": round(r_rn, 4),
                    "weight": w_rn,
                    "risk_contribution": round(risk_rn_contrib, 4),
                    "is_primary_consensus": bool(rn_cfg["is_primary_consensus"]),
                    "val_roc_auc": rn_cfg["val_roc_auc"],
                },
                "segformer_b2": {
                    "model": "segformer_b2",
                    "defect_pixel_percentage": round(defect_pct, 2),
                    "segmentation_threshold": float(
                        segmentation_result.get("threshold", sg_cfg["mask_threshold"])
                    ),
                    "decision_threshold_pct": sg_cfg["threshold"],
                    "verdict": v_sg,
                    "normalized_risk": round(r_sg, 4),
                    "weight": w_sg,
                    "risk_contribution": round(risk_sg_contrib, 4),
                    "is_primary_consensus": bool(sg_cfg["is_primary_consensus"]),
                    "val_roc_auc": sg_cfg["val_roc_auc"],
                },
                "patchcore_resnet18": {
                    "model": "patchcore_resnet18",
                    "anomaly_score": round(anomaly_score, 6),
                    "score_type": "raw Euclidean feature distance (not a probability)",
                    "is_probability": False,
                    "threshold": pc_cfg["threshold"],
                    "verdict": v_pc,
                    "normalized_risk": round(r_pc, 4),
                    "weight": w_pc,
                    "risk_contribution": round(risk_pc_contrib, 4),
                    "is_primary_consensus": bool(pc_cfg["is_primary_consensus"]),
                    "val_roc_auc_all": pc_cfg["val_roc_auc_all"],
                    "val_roc_auc_unseen_good": pc_cfg["val_roc_auc_unseen_good"],
                },
            },
            "calibration": {
                "status": self.config["calibration_status"],
                "source_split": self.config["source_split"],
                "independent_test_set_used": self.config["independent_test_set_used"],
                "scoring_formula": self.config["scoring_formula"],
                "uncertain_score_band": policy["uncertain_score_band"],
                "limitations": self.config["limitations"],
                "validation_performance": cat_cfg["validation_performance"],
            },
        }

    @staticmethod
    def _build_explanation(
        category: str,
        final_status: str,
        final_score: float,
        p_defective: float,
        clf_pred: str,
        clf_conf: float,
        v_rn: str,
        rn_thr: float,
        defect_pct: float,
        v_sg: str,
        sg_thr: float,
        sg_primary: bool,
        anomaly_score: float,
        v_pc: str,
        pc_thr: float,
        all_agree: bool,
        reasons: List[str],
    ) -> str:
        parts = [
            f"Final status for {category.upper()} is {final_status} "
            f"(composite inspection score: {final_score:.2f}%)."
        ]

        if reasons:
            parts.append(" ".join(reasons))
        elif final_status == "GOOD":
            parts.append(
                "All primary models agree the image is within the normal validation range."
            )
        elif final_status == "DEFECTIVE":
            parts.append(
                "All primary models agree defect/anomaly evidence exceeds validation thresholds."
            )

        parts.append(
            f"ResNet18 predicted {clf_pred.upper()} ({clf_conf:.2f}% confidence; "
            f"defective prob {p_defective * 100:.1f}% vs {rn_thr * 100:.0f}% threshold -> {v_rn})."
        )
        parts.append(
            f"PatchCore measured raw anomaly distance {anomaly_score:.4f} "
            f"(vs {pc_thr:.4f} validation threshold -> {v_pc}; distance is not a probability)."
        )
        seg_note = (
            "" if sg_primary
            else " [lower-weighted auxiliary evidence due to weaker validation AUC on this category]"
        )
        parts.append(
            f"SegFormer-B2 flagged {defect_pct:.2f}% defect pixels "
            f"(vs {sg_thr:.2f}% threshold -> {v_sg}){seg_note}."
        )

        if not all_agree and not reasons:
            parts.append(
                "Note: an auxiliary model differed from primary consensus and still contributed to the score."
            )

        return " ".join(parts)


def _pretty_name(model_key: str) -> str:
    return {
        "resnet18": "ResNet18",
        "segformer_b2": "SegFormer-B2",
        "patchcore_resnet18": "PatchCore",
    }.get(model_key, model_key)
