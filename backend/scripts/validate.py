"""Milestone 4 — model validation on the full MVTec AD test split (1,725 images).

Reports every model metric listed in the project brief:
  AI model performance     accuracy · precision · recall · F1 · mAP (+ AUROC)
  Manufacturing metrics    inspection automation rate · defect identification accuracy · false detection rate
  Localisation             share of real defects hit by a predicted region, region precision, pixel AUROC
  Classification           cross-validated type accuracy / macro-F1
  Severity size            area calibration error under 5-fold cross-validation (held-out, not in-sample)

Writes backend/models/validation.json and docs/VALIDATION_REPORT.md.

    python scripts/validate.py
"""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.ml import service as ml  # noqa: E402
from app.ml.classifier import stratified_folds  # noqa: E402
from app.services import mvtec, severity  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def pct(x):
    return "—" if x is None else f"{x * 100:.1f}"


def cv_area_error(pred: np.ndarray, true: np.ndarray, k: int = 5) -> dict:
    """Held-out multiplicative size error: fit calibration on k-1 folds, measure on the remaining one."""
    ok = (pred > 0) & (true > 0)
    pred, true = pred[ok], true[ok]
    if len(pred) < 10:
        return {"n": int(len(pred))}
    folds = np.arange(len(pred)) % k
    np.random.default_rng(0).shuffle(folds)
    errs = []
    for f in range(k):
        tr, te = folds != f, folds == f
        cal = ml.fit_area_calibration(pred[tr], true[tr])
        est = np.exp(cal["a"] + cal["b"] * np.log(pred[te]))
        errs.extend(np.abs(np.log(true[te]) - np.log(est)))
    raw = np.abs(np.log(true) - np.log(pred))
    return {"n": int(len(pred)), "raw_factor": round(float(np.exp(np.median(raw))), 2),
            "heldout_factor": round(float(np.exp(np.median(errs))), 2)}


def main() -> None:
    size = get_settings().model_image_size
    out = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "categories": []}
    t_all = time.perf_counter()
    for cat in mvtec.list_categories():
        if not ml.has_model(cat):
            continue
        det = ml.read_metrics(cat)
        clf = ml.read_classifier_metrics(cat) or {}
        model = ml.load_model(cat)
        test = mvtec.list_samples(cat, "test")
        hits = n_def = 0
        regions_total = regions_on_defect = 0
        pred_area, true_area = [], []
        auto = flagged = 0
        for i in range(0, len(test), 8):
            chunk = test[i : i + 8]
            imgs = [cv2.resize(cv2.imread(str(s.path)), (size, size), interpolation=cv2.INTER_AREA) for s in chunk]
            for s, p in zip(chunk, model.predict_many(imgs)):
                if p.is_defective:
                    flagged += 1
                    # automation: would this part be decided without a human? (confidence ≥ 70 and not Medium)
                    c = ml.classify(cat, model, None, scored=p.scored)
                    sev = severity.assess(cat, p.normalized, p.regions, c and c["defect_type"], c and c["probability"],
                                          area=ml.calibrated_area(cat, sum(r["area"] for r in p.regions)))
                    auto += (not sev["needs_review"]) and sev["severity_level"] != "medium"
                if s.label == "good" or s.mask_path is None:
                    continue
                n_def += 1
                mask = cv2.resize(cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE), (size, size), interpolation=cv2.INTER_NEAREST) > 127
                true_area.append(float(mask.mean()))
                pred_area.append(sum(r["area"] for r in p.regions) if p.is_defective else 0.0)
                if p.is_defective and p.regions:
                    covered = np.zeros_like(mask)
                    for r in p.regions:
                        x0, y0 = int(r["x"] * size), int(r["y"] * size)
                        x1, y1 = int((r["x"] + r["w"]) * size) + 1, int((r["y"] + r["h"]) * size) + 1
                        covered[y0:y1, x0:x1] = True
                        regions_total += 1
                        regions_on_defect += bool(mask[y0:y1, x0:x1].any())
                    hits += bool((covered & mask).any())
        row = {
            "category": cat,
            "n_test": det["n_test"], "n_defective": det["n_test_defective"],
            "image_auroc": det["image_auroc"], "pixel_auroc": det["pixel_auroc"], "ap": det["average_precision"],
            "accuracy": det["accuracy"], "precision": det["precision"], "recall": det["recall"], "f1": det["f1"],
            "false_detection_rate": det["false_positive_rate"],
            "localisation_hit_rate": round(hits / n_def, 4) if n_def else None,
            "region_precision": round(regions_on_defect / regions_total, 4) if regions_total else None,
            "type_accuracy_cv": clf.get("accuracy"), "type_macro_f1_cv": clf.get("macro_f1"), "n_types": len(clf.get("classes", [])),
            "automation_rate": round(auto / flagged, 4) if flagged else None,
            "size_error": cv_area_error(np.array(pred_area), np.array(true_area)),
            "ms_per_image": det["ms_per_image"],
        }
        out["categories"].append(row)
        print(f"{cat:11} AP {row['ap']:.3f}  F1 {row['f1']:.3f}  loc-hit {row['localisation_hit_rate']}  "
              f"auto {row['automation_rate']}  size x{row['size_error'].get('raw_factor')}->x{row['size_error'].get('heldout_factor')} (held-out)", flush=True)

    rows = out["categories"]
    mean = lambda k: float(np.mean([r[k] for r in rows if r[k] is not None]))  # noqa: E731
    conf = {k: sum(ml.read_metrics(r["category"])["confusion"][k] for r in rows) for k in ("tp", "fp", "tn", "fn")}
    multi = [r for r in rows if r["n_types"] > 1]
    n_multi = sum(r["n_defective"] for r in multi)
    out["summary"] = {
        "categories": len(rows), "test_images": sum(r["n_test"] for r in rows),
        "mAP": mean("ap"), "mean_image_auroc": mean("image_auroc"), "mean_pixel_auroc": mean("pixel_auroc"),
        "mean_precision": mean("precision"), "mean_recall": mean("recall"), "mean_f1": mean("f1"),
        "pooled": {**conf, "accuracy": (conf["tp"] + conf["tn"]) / sum(conf.values()),
                   "false_detection_rate": conf["fp"] / (conf["fp"] + conf["tn"]),
                   "defect_identification_rate": conf["tp"] / (conf["tp"] + conf["fn"])},
        "localisation_hit_rate": mean("localisation_hit_rate"), "region_precision": mean("region_precision"),
        "type_accuracy_cv_weighted": sum(r["type_accuracy_cv"] * r["n_defective"] for r in multi) / n_multi,
        "type_macro_f1_cv_mean": float(np.mean([r["type_macro_f1_cv"] for r in multi])),
        "automation_rate": mean("automation_rate"),
        "size_error_raw": float(np.median([r["size_error"]["raw_factor"] for r in rows if "raw_factor" in r["size_error"]])),
        "size_error_heldout": float(np.median([r["size_error"]["heldout_factor"] for r in rows if "heldout_factor" in r["size_error"]])),
        "mean_ms_per_image": mean("ms_per_image"),
        "runtime_s": round(time.perf_counter() - t_all, 1),
    }
    (get_settings().models_dir / "validation.json").write_text(json.dumps(out, indent=2))
    write_report(out)
    print(json.dumps(out["summary"], indent=2))


def write_report(out: dict) -> None:
    s, rows = out["summary"], out["categories"]
    p = s["pooled"]
    L = [
        "# VisionInspect AI: Model Validation Report",
        "",
        f"Generated {out['generated_at']} by `backend/scripts/validate.py` on the full **MVTec AD test split** "
        f"({s['test_images']:,} images, {s['categories']} product categories). The raw numbers are in `backend/models/validation.json`.",
        "",
        "## Summary: performance metrics from the brief",
        "",
        "| Group | Metric | Result |",
        "|---|---|--:|",
        f"| AI model performance | **Defect detection accuracy** (pooled over all test images) | **{pct(p['accuracy'])}%** |",
        f"| | Precision (mean of 15) | {pct(s['mean_precision'])}% |",
        f"| | Recall (mean of 15) | {pct(s['mean_recall'])}% |",
        f"| | F1-score (mean of 15) | {pct(s['mean_f1'])}% |",
        f"| | **mAP** (mean average precision across the 15 categories) | **{pct(s['mAP'])}%** |",
        f"| | Image AUROC / pixel AUROC (mean) | {pct(s['mean_image_auroc'])}% / {pct(s['mean_pixel_auroc'])}% |",
        f"| Manufacturing performance | **Inspection automation rate** (flagged parts decided without manual review) | **{pct(s['automation_rate'])}%** |",
        f"| | **Defect identification accuracy** (share of real defects detected) | **{pct(p['defect_identification_rate'])}%** |",
        f"| | **False defect detection rate** (good parts wrongly flagged) | **{pct(p['false_detection_rate'])}%** ({p['fp']} of {p['fp'] + p['tn']}) |",
        f"| | Defect type classification accuracy (5-fold CV, 72 types) | {pct(s['type_accuracy_cv_weighted'])}% (macro-F1 {pct(s['type_macro_f1_cv_mean'])}%) |",
        f"| Localisation | Real defects hit by a predicted region | {pct(s['localisation_hit_rate'])}% |",
        f"| | Predicted regions that touch a real defect | {pct(s['region_precision'])}% |",
        f"| | Defect size error, typical factor (**held-out**, 5-fold) | ×{s['size_error_raw']:.2f} raw → **×{s['size_error_heldout']:.2f}** calibrated |",
        f"| System | Model inference (backbone + scoring, 224 px, CPU) | {s['mean_ms_per_image']:.0f} ms/image |",
        "",
        "System-level speed, response times and concurrency are in `docs/PERFORMANCE.md`.",
        "",
        "## By category",
        "",
        "| Category | Test (defective) | AP | Precision | Recall | F1 | False-detect | Loc. hit | Type acc. (CV) | Automation | Size error raw→held-out |",
        "|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|",
    ]
    for r in rows:
        se = r["size_error"]
        L.append(f"| `{r['category']}` | {r['n_test']} ({r['n_defective']}) | {pct(r['ap'])} | {pct(r['precision'])} | {pct(r['recall'])} | "
                 f"{pct(r['f1'])} | {pct(r['false_detection_rate'])} | {pct(r['localisation_hit_rate'])} | "
                 f"{pct(r['type_accuracy_cv']) if r['n_types'] > 1 else 'n/a (1 type)'} | {pct(r['automation_rate'])} | "
                 f"×{se.get('raw_factor', '—')} → ×{se.get('heldout_factor', '—')} |")
    L += [
        "",
        "## Method",
        "",
        "- **Detection** (PatchCore, ResNet-18): trained only on `train/good`. The thresholds are calibrated on 10% of the good images that were held back, with no defect labels used. Evaluated on the full test split.",
        "- **mAP:** image-level average precision (area under the precision–recall curve) for each category, then averaged over the 15 categories. Each category is one \"class\" of inspection task.",
        "- **Localisation hit:** a defective test image counts as a hit when at least one predicted region box overlaps its ground-truth defect mask.",
        "- **Classification:** stratified 5-fold cross-validation over the labelled defect images, so every image is scored by a model that didn't train on it.",
        "- **Automation rate:** the share of flagged parts whose decision is automatic. That means confidence of at least 70 and a severity that isn't Medium, since Medium is always reviewed.",
        "- **Size calibration:** fitted on 4 folds and measured on the 5th. That makes this a held-out estimate, unlike the in-sample figure reported in Milestone 3.",
        "",
        "## Limitations",
        "",
        "- The detection threshold is calibrated on good parts only. That keeps false alarms very low, but costs recall on subtle defects (screw, grid, capsule, pill).",
        "- Logical defects, such as cable `cable_swap`, are hard for a patch-based detector because each patch looks normal on its own.",
        "- Defect-type labels exist only in MVTec's test split. The classifier's reported accuracy is cross-validated, but the deployed classifier was fitted on all of them.",
    ]
    (ROOT / "docs" / "VALIDATION_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
