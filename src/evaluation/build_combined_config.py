import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRICS_PATH = PROJECT_ROOT / "results" / "combined_validation_metrics.json"
CONFIG_PATH = PROJECT_ROOT / "configs" / "combined_inspection_config.json"

GOOD_SCORE_MIN = 65.0       # defect risk R < 0.35 -> GOOD (if consensus agrees)
DEFECTIVE_SCORE_MAX = 35.0  # defect risk R > 0.65 -> DEFECTIVE (if consensus agrees)
PRIMARY_CONSENSUS_MIN_AUC = 0.80


def piecewise_linear_risk(value: float, low: float, threshold: float, high: float) -> float:
    if value <= threshold:
        return 0.5 * float(np.clip((value - low) / max(threshold - low, 1e-8), 0.0, 1.0))
    return 0.5 + 0.5 * float(np.clip((value - threshold) / max(high - threshold, 1e-8), 0.0, 1.0))


def main():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)

    config = {
        "version": "1.0.0",
        "calibration_status": "validation_calibrated_with_caveats",
        "source_split": "classification_split/{category}/val",
        "independent_test_set_used": False,
        "scoring_formula": (
            "Each model output is mapped to a normalized defect risk index r_i in [0, 1] using "
            "validation-anchored centered piecewise-linear calibration: "
            "if x <= t: r = 0.5 * clip((x - low) / (t - low), 0, 1); "
            "if x > t: r = 0.5 + 0.5 * clip((x - t) / (high - t), 0, 1). "
            "Weighted defect risk R = w_rn * r_rn + w_sg * r_sg + w_pc * r_pc (weights sum to 1, "
            "proportional to max(validation_ROC_AUC - 0.5, 0.05)). "
            "Final inspection score = round((1 - R) * 100, 2), bounded in [0, 100]."
        ),
        "score_interpretation": (
            "Composite inspection score (0-100%, higher = closer to normal validation reference). "
            "This score is NOT a guaranteed probability of product quality. "
            "PatchCore anomaly_score is a raw Euclidean feature distance (not a probability)."
        ),
        "decision_policy": {
            "good_score_min": GOOD_SCORE_MIN,
            "defective_score_max": DEFECTIVE_SCORE_MAX,
            "uncertain_score_band": [DEFECTIVE_SCORE_MAX, GOOD_SCORE_MIN],
            "primary_consensus_min_val_auc": PRIMARY_CONSENSUS_MIN_AUC,
            "rules": [
                "Primary consensus models are those with validation ROC-AUC >= 0.80 (all three models still contribute to the final score via their calibrated weights).",
                "If primary consensus models disagree on GOOD vs DEFECTIVE -> REVIEW REQUIRED.",
                "If final_score is within [35.0, 65.0] (uncertain evidence zone) -> REVIEW REQUIRED.",
                "Else if final_score < 35.0 -> DEFECTIVE.",
                "Else (final_score > 65.0 and primary consensus models agree) -> GOOD.",
            ],
        },
        "limitations": [
            "Validation sample sizes are modest (cable n=56, capsule n=53, hazelnut n=75); thresholds should be re-verified on a larger held-out calibration cohort before production deployment.",
            "Normal images in classification_split/*/val/good include train_* images from the same pool used to sample the PatchCore memory bank (randomly subsampled to 12,000 vectors). Unseen normal counts (good_*) are small (cable=8, capsule=4, hazelnut=5), so PatchCore AUCs are reported for both pools.",
            "SegFormer-B2 was trained on synthetic defects and shows weaker real-defect discrimination on cable (val AUC=0.6896) and capsule (val AUC=0.5321) compared to hazelnut (val AUC=0.9369); it therefore carries smaller weights on cable/capsule and is excluded from hard disagreement vetoes there.",
            "The final score is a heuristic calibrated index combining heterogeneous model outputs, not a calibrated posterior probability.",
        ],
        "categories": {},
    }

    for category, info in metrics["categories"].items():
        auc_rn = float(info["resnet18"]["roc_auc"])
        auc_sg = float(info["segformer_b2"]["defect_pct_roc_auc"])
        auc_pc = float(info["patchcore_resnet18"]["roc_auc_all_val"])
        auc_pc_oos = info["patchcore_resnet18"]["roc_auc_unseen_good_vs_def"]

        # Excess AUC above random chance (0.5), floored at 0.05 so all three models contribute
        e_rn = max(auc_rn - 0.5, 0.05)
        e_sg = max(auc_sg - 0.5, 0.05)
        e_pc = max(auc_pc - 0.5, 0.05)
        total_e = e_rn + e_sg + e_pc
        w_rn = round(e_rn / total_e, 2)
        w_pc = round(e_pc / total_e, 2)
        w_sg = round(1.0 - w_rn - w_pc, 2)

        # ResNet18 anchors (probability of defective class)
        if category == "cable":
            rn_low, rn_thr, rn_high = 0.10, 0.50, 0.90
        elif category == "capsule":
            rn_low, rn_thr, rn_high = 0.10, 0.43, 0.90
        else:  # hazelnut: clean gap between max good (0.1055) and min def (0.5561)
            rn_low, rn_thr, rn_high = 0.10, 0.35, 0.90

        # SegFormer-B2 anchors (defect_pixel_percentage at binary threshold 0.5)
        sg_g = info["segformer_b2"]["good_defect_pct"]
        sg_d = info["segformer_b2"]["defective_defect_pct"]
        sg_low = round(float(sg_g["median"]), 4)
        sg_high = round(float(max(sg_d["p90"], sg_low + 0.1)), 4)
        if category == "cable":
            sg_thr = 0.05
        elif category == "capsule":
            sg_thr = 0.16
        else:
            sg_thr = 1.05

        # PatchCore anchors (raw Euclidean top-1% mean distance, NOT probability)
        pc_g = info["patchcore_resnet18"]["good_all"]
        pc_d = info["patchcore_resnet18"]["defective"]
        pc_low = round(float(pc_g["median"]), 6)
        pc_high = round(float(pc_d["p90"]), 6)
        if category == "cable":
            # Exact midpoint between validation good max (0.661709) and defective min (0.666168)
            pc_thr = round((float(pc_g["max"]) + float(pc_d["min"])) / 2.0, 6)
            pc_thr_method = "midpoint between val good max and val defective min"
        elif category == "capsule":
            pc_thr = 0.45
            pc_thr_method = "best F1 threshold on all validation samples"
        else:
            # Conservative midpoint between val good p95 (0.707169) and val defective min (0.709364)
            pc_thr = round((float(pc_g["p95"]) + float(pc_d["min"])) / 2.0, 6)
            pc_thr_method = "midpoint between val good p95 and val defective min"

        # Compute validation-split summary metrics for the combined engine
        y, risks, verdicts = [], [], []
        for r in info["records"]:
            r_rn = piecewise_linear_risk(r["resnet_p_defective"], rn_low, rn_thr, rn_high)
            r_sg = piecewise_linear_risk(r["segformer_defect_pct"], sg_low, sg_thr, sg_high)
            r_pc = piecewise_linear_risk(r["patchcore_score"], pc_low, pc_thr, pc_high)
            risk = float(np.clip(w_rn * r_rn + w_sg * r_sg + w_pc * r_pc, 0.0, 1.0))
            score = (1.0 - risk) * 100.0
            y.append(r["y"])
            risks.append(risk)

            votes = [
                "defective" if r["resnet_p_defective"] >= rn_thr else "good",
                "defective" if r["patchcore_score"] >= pc_thr else "good",
            ]
            if auc_sg >= PRIMARY_CONSENSUS_MIN_AUC:
                votes.append("defective" if r["segformer_defect_pct"] >= sg_thr else "good")

            disagree = len(set(votes)) > 1
            uncertain = DEFECTIVE_SCORE_MAX <= score <= GOOD_SCORE_MIN
            if disagree or uncertain:
                verdicts.append("REVIEW REQUIRED")
            elif score < DEFECTIVE_SCORE_MAX:
                verdicts.append("DEFECTIVE")
            else:
                verdicts.append("GOOD")

        bin_pred = [1 if rk >= 0.5 else 0 for rk in risks]
        auto_decided = [(yi, vi) for yi, vi in zip(y, verdicts) if vi != "REVIEW REQUIRED"]
        auto_acc = (
            sum((vi == "DEFECTIVE") == bool(yi) for yi, vi in auto_decided) / len(auto_decided)
            if auto_decided else 0.0
        )

        config["categories"][category] = {
            "weights": {
                "resnet18": w_rn,
                "segformer_b2": w_sg,
                "patchcore_resnet18": w_pc,
            },
            "models": {
                "resnet18": {
                    "metric": "defective_probability",
                    "low": rn_low,
                    "threshold": rn_thr,
                    "high": rn_high,
                    "is_primary_consensus": auc_rn >= PRIMARY_CONSENSUS_MIN_AUC,
                    "val_roc_auc": auc_rn,
                },
                "segformer_b2": {
                    "metric": "defect_pixel_percentage",
                    "mask_threshold": 0.5,
                    "low": sg_low,
                    "threshold": sg_thr,
                    "high": sg_high,
                    "is_primary_consensus": auc_sg >= PRIMARY_CONSENSUS_MIN_AUC,
                    "val_roc_auc": auc_sg,
                },
                "patchcore_resnet18": {
                    "metric": "anomaly_score_top1pct_l2_distance",
                    "is_probability": False,
                    "low": pc_low,
                    "threshold": pc_thr,
                    "high": pc_high,
                    "threshold_method": pc_thr_method,
                    "is_primary_consensus": auc_pc >= PRIMARY_CONSENSUS_MIN_AUC,
                    "val_roc_auc_all": auc_pc,
                    "val_roc_auc_unseen_good": auc_pc_oos,
                },
            },
            "validation_performance": {
                "counts": info["counts"],
                "combined_roc_auc": round(float(roc_auc_score(y, risks)), 4),
                "binary_at_50": {
                    "accuracy": round(float(accuracy_score(y, bin_pred)), 4),
                    "precision": round(float(precision_score(y, bin_pred, zero_division=0)), 4),
                    "recall": round(float(recall_score(y, bin_pred, zero_division=0)), 4),
                    "f1": round(float(f1_score(y, bin_pred, zero_division=0)), 4),
                },
                "three_way_policy": {
                    "good_count": verdicts.count("GOOD"),
                    "defective_count": verdicts.count("DEFECTIVE"),
                    "review_required_count": verdicts.count("REVIEW REQUIRED"),
                    "auto_decided_count": len(auto_decided),
                    "auto_decided_accuracy": round(float(auto_acc), 4),
                },
            },
        }

    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

    print(f"Wrote combined inspection config to: {CONFIG_PATH}")
    for cat, c in config["categories"].items():
        vp = c["validation_performance"]
        print(
            f"  {cat.upper()}: weights={c['weights']} | AUC={vp['combined_roc_auc']} "
            f"| 3-way auto-acc={vp['three_way_policy']['auto_decided_accuracy']} "
            f"({vp['three_way_policy']['auto_decided_count']}/{vp['counts']['total']})"
        )


if __name__ == "__main__":
    main()
