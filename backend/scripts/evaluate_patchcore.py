"""Evaluate PatchCore using VisionInspect AI inference and quality-decision rules.

Usage:
    python scripts/evaluate_patchcore.py --test-dir <path-to-mvtec-bottle-test>
    python scripts/evaluate_patchcore.py --manifest <path-to-bottle_custom_split.csv>
"""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
import sys
from typing import List, Tuple

import numpy as np

# Ensure backend/ is on sys.path when run from backend/ or repo root
BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.services.patchcore_service import load_patchcore_model, predict_patchcore  # noqa: E402
from app.services.quality_rules import evaluate_quality_decision  # noqa: E402

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
EXPECTED_SUBDIRS = ("good", "broken_large", "broken_small", "contamination")


def collect_from_test_dir(test_dir: Path) -> List[Tuple[Path, str, int]]:
    """Collect (image_path, defect_category, actual_label) from MVTec bottle/test."""
    if not test_dir.is_dir():
        raise FileNotFoundError(
            f"MVTec AD bottle/test directory not found: '{test_dir}'. "
            "Provide --test-dir pointing to the folder containing good/, "
            "broken_large/, broken_small/, and contamination/."
        )

    samples: List[Tuple[Path, str, int]] = []
    for subdir in EXPECTED_SUBDIRS:
        folder = test_dir / subdir
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Expected category subdirectory '{folder}' not found in '{test_dir}'."
            )
        actual_label = 0 if subdir == "good" else 1
        images = sorted(
            p for p in folder.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in images:
            samples.append((img_path, subdir, actual_label))

    return samples


def collect_from_manifest(manifest_path: Path) -> List[Tuple[Path, str, int]]:
    """Collect test-split samples from bottle_custom_split.csv."""
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest CSV not found: '{manifest_path}'.")

    samples: List[Tuple[Path, str, int]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("project_split", "").strip().lower() != "test":
                continue
            img_path = Path(row["image_path"])
            if not img_path.is_file():
                raise FileNotFoundError(f"Test image in manifest not found: '{img_path}'.")
            actual_label = int(row["is_anomaly"])
            category_name = img_path.parent.name
            samples.append((img_path, category_name, actual_label))

    return samples


def compute_metrics(rows: List[dict]) -> dict:
    """Compute confusion matrix and binary classification metrics."""
    tp = sum(1 for r in rows if r["actual_label"] == 1 and r["predicted_defective"] == 1)
    tn = sum(1 for r in rows if r["actual_label"] == 0 and r["predicted_defective"] == 0)
    fp = sum(1 for r in rows if r["actual_label"] == 0 and r["predicted_defective"] == 1)
    fn = sum(1 for r in rows if r["actual_label"] == 1 and r["predicted_defective"] == 0)

    total = len(rows)
    accuracy = (tp + tn) / total if total else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    per_category = defaultdict(lambda: {"PASS": 0, "REVIEW": 0, "REWORK": 0, "REJECT": 0, "total": 0})
    for r in rows:
        cat = r["category_subdir"]
        dec = r["predicted_decision"]
        per_category[cat][dec] = per_category[cat].get(dec, 0) + 1
        per_category[cat]["total"] += 1

    return {
        "total": total,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1": f1,
        "fpr": fpr,
        "per_category": dict(per_category),
    }


def evaluate(samples: List[Tuple[Path, str, int]], output_dir: Path) -> None:
    """Run PatchCore inference + quality decision rules without touching the DB."""
    if not samples:
        raise RuntimeError("No test images were collected for evaluation.")

    loaded = load_patchcore_model(category="bottle")
    rows: List[dict] = []

    for img_path, category_subdir, actual_label in samples:
        inf = predict_patchcore(image_path=img_path, category="bottle")
        mask_bin = (np.asarray(inf.binary_mask) > 0).astype(np.uint8)
        total_pixels = max(int(mask_bin.shape[0] * mask_bin.shape[1]), 1)
        defect_area_px = int(mask_bin.sum())
        defect_area_pct = round((defect_area_px / total_pixels) * 100.0, 4)

        # Count connected components using OpenCV if available, else 1 when nonzero
        try:
            import cv2
            num_labels, _, _, _ = cv2.connectedComponentsWithStats(mask_bin, connectivity=8)
            region_count = max(num_labels - 1, 0)
        except ImportError:
            region_count = 1 if defect_area_px > 0 else 0

        qc = evaluate_quality_decision(
            category="bottle",
            model_name="patchcore",
            anomaly_score=inf.image_score,
            threshold=inf.threshold_used,
            defect_area_px=defect_area_px,
            defect_area_pct=defect_area_pct,
            region_count=region_count,
        )

        predicted_defective = 0 if qc.decision == "PASS" else 1
        rows.append(
            {
                "image_path": str(img_path),
                "filename": img_path.name,
                "category_subdir": category_subdir,
                "actual_label": actual_label,
                "predicted_decision": qc.decision,
                "predicted_defective": predicted_defective,
                "image_anomaly_score": round(float(inf.image_score), 6),
                "image_threshold": round(float(inf.threshold_used), 6),
                "pixel_threshold": round(float(inf.pixel_threshold_used or loaded.pixel_threshold), 6),
                "defect_pixel_count": defect_area_px,
                "defect_area_pct": defect_area_pct,
                "region_count": region_count,
                "processing_time_ms": round(float(inf.inference_time_ms), 2),
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "patchcore_eval_predictions.csv"
    summary_path = output_dir / "patchcore_eval_summary.txt"

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    m = compute_metrics(rows)
    lines = [
        "================================================================",
        "VISIONINSPECT AI - PATCHCORE TEST SPLIT EVALUATION SUMMARY",
        "================================================================",
        f"Total Images:        {m['total']}",
        f"Image Threshold:     {loaded.image_threshold:.8f}",
        f"Pixel Threshold:     {loaded.pixel_threshold:.8f}",
        "",
        "Confusion Matrix (Normal=PASS vs Defective=REVIEW/REWORK/REJECT):",
        f"  TN (Normal -> PASS):       {m['tn']}",
        f"  FP (Normal -> Flagged):    {m['fp']}",
        f"  FN (Defective -> PASS):    {m['fn']}",
        f"  TP (Defective -> Flagged): {m['tp']}",
        "",
        "Classification Metrics:",
        f"  Accuracy:     {m['accuracy']:.4f}",
        f"  Precision:    {m['precision']:.4f}",
        f"  Recall:       {m['recall']:.4f}",
        f"  Specificity:  {m['specificity']:.4f}",
        f"  F1-Score:     {m['f1']:.4f}",
        f"  FPR:          {m['fpr']:.4f}",
        "",
        "Per-Category Decision Distribution:",
    ]
    for cat in EXPECTED_SUBDIRS:
        if cat in m["per_category"]:
            c = m["per_category"][cat]
            lines.append(
                f"  {cat:<15} total={c['total']:<2} | PASS={c['PASS']} REVIEW={c['REVIEW']} REWORK={c['REWORK']} REJECT={c['REJECT']}"
            )
    lines.append("================================================================")

    summary_text = "\n".join(lines)
    summary_path.write_text(summary_text, encoding="utf-8")
    print(summary_text)
    print(f"\nSaved predictions CSV: {csv_path}")
    print(f"Saved summary report:  {summary_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate PatchCore on MVTec AD bottle test split.")
    parser.add_argument(
        "--test-dir",
        type=Path,
        default=BACKEND_DIR.parent / "data" / "mvtec_ad" / "bottle" / "test",
        help="Path to MVTec AD bottle/test directory.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional path to bottle_custom_split.csv manifest.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=BACKEND_DIR / "eval_outputs",
        help="Directory to write CSV and summary files.",
    )
    args = parser.parse_args()

    try:
        if args.manifest is not None:
            samples = collect_from_manifest(args.manifest)
        else:
            samples = collect_from_test_dir(args.test_dir)
        evaluate(samples, args.output_dir)
        return 0
    except Exception as exc:
        print(f"EVALUATION ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
