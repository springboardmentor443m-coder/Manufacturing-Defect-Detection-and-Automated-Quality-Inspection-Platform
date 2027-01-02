import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, precision_score, recall_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.backend.model_loader import VisionAIModelLoader
from src.backend.prediction import VisionAIPredictor


def summarize(values):
    if not values:
        return None
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "min": round(float(arr.min()), 6),
        "p10": round(float(np.percentile(arr, 10)), 6),
        "p25": round(float(np.percentile(arr, 25)), 6),
        "median": round(float(np.percentile(arr, 50)), 6),
        "p75": round(float(np.percentile(arr, 75)), 6),
        "p90": round(float(np.percentile(arr, 90)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "p99": round(float(np.percentile(arr, 99)), 6),
        "max": round(float(arr.max()), 6),
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std()), 6),
    }


def best_f1_threshold(y_true, scores, grid):
    y_true = np.asarray(y_true, dtype=int)
    scores = np.asarray(scores, dtype=float)
    best = {"threshold": float(grid[0]), "f1": -1.0, "precision": 0.0, "recall": 0.0}
    for thr in grid:
        pred = (scores >= thr).astype(int)
        f1 = f1_score(y_true, pred, zero_division=0)
        if f1 > best["f1"]:
            best = {
                "threshold": round(float(thr), 6),
                "f1": round(float(f1), 4),
                "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
            }
    return best


def main():
    loader = VisionAIModelLoader(PROJECT_ROOT)
    predictor = VisionAIPredictor(loader)

    split_root = PROJECT_ROOT / "classification_split"
    output = {
        "source_split": "classification_split/{category}/val",
        "note": (
            "Computed strictly on the validation split (never the independent test split). "
            "PatchCore good samples are reported both overall and split into train_* "
            "(source pool used to build the PatchCore memory bank) vs good_* (unseen normal images)."
        ),
        "categories": {},
    }

    for category in loader.categories:
        print(f"\n=== Profiling VALIDATION split for {category.upper()} ===")
        val_dir = split_root / category / "val"
        records = []

        # Collect image paths
        samples = []
        for label_name in ["good", "defective"]:
            folder = val_dir / label_name
            for p in sorted(folder.iterdir()):
                if p.is_file() and p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                    samples.append((p, label_name))

        print(f"Total validation images: {len(samples)}")

        # Load models once for fast validation profiling (read-only)
        import torch
        import torch.nn.functional as F
        from src.models.models import PatchCoreResNet18

        clf_model, class_mapping = loader.load_classification(category)
        seg_model = loader.load_segmentation(category)
        memory_bank = loader.load_patchcore(category).float().cpu()
        pc_model = PatchCoreResNet18().to(loader.device)
        pc_model.eval()

        print(f"class_mapping for {category}: {class_mapping}")
        def_idx = class_mapping["defective"]
        good_idx = class_mapping["good"]

        for idx, (path, label_name) in enumerate(samples):
            img = Image.open(path).convert("RGB")

            # 1. ResNet18
            clf_tensor = predictor.classification_transform(img).unsqueeze(0).to(loader.device)
            with torch.inference_mode():
                logits = clf_model(clf_tensor)
                probs = torch.softmax(logits, dim=1)[0]
            p_def = float(probs[def_idx].item())
            p_good = float(probs[good_idx].item())
            clf_pred = "defective" if p_def >= p_good else "good"

            # 2. SegFormer-B2
            insp_tensor = predictor._inspection_tensor(img)
            with torch.inference_mode():
                seg_logits = seg_model(insp_tensor)
                seg_prob = torch.sigmoid(seg_logits).squeeze().cpu().numpy()
            seg_mask = (seg_prob >= 0.5).astype(np.uint8)
            defect_pct = float(seg_mask.mean() * 100.0)
            seg_flat = seg_prob.reshape(-1)
            seg_top_k = max(1, len(seg_flat) // 100)
            seg_top1_prob = float(np.mean(np.partition(seg_flat, -seg_top_k)[-seg_top_k:]))
            seg_max_prob = float(seg_prob.max())

            # 3. PatchCore ResNet18
            with torch.inference_mode():
                features = pc_model(insp_tensor)
                _, c, h, w = features.shape
                query = features.permute(0, 2, 3, 1).reshape(-1, c).cpu()
                dists = []
                for start in range(0, len(query), 256):
                    d = torch.cdist(query[start:start + 256], memory_bank)
                    dists.append(d.min(dim=1).values)
                amap = torch.cat(dists).reshape(h, w)
                amap = F.interpolate(
                    amap[None, None].to(loader.device),
                    size=(predictor.inspection_size, predictor.inspection_size),
                    mode="bilinear",
                    align_corners=False,
                ).squeeze().cpu().numpy()
            pc_flat = amap.reshape(-1)
            pc_top_k = max(1, len(pc_flat) // 100)
            pc_score = float(np.mean(np.partition(pc_flat, -pc_top_k)[-pc_top_k:]))

            origin = "defective"
            if label_name == "good":
                origin = "train_pool" if path.name.startswith("train_") else "unseen_good"

            records.append({
                "filename": path.name,
                "label": label_name,
                "y": 1 if label_name == "defective" else 0,
                "origin": origin,
                "resnet_p_defective": round(p_def, 6),
                "resnet_p_good": round(p_good, 6),
                "resnet_pred": clf_pred,
                "segformer_defect_pct": round(defect_pct, 4),
                "segformer_top1_prob": round(seg_top1_prob, 6),
                "segformer_max_prob": round(seg_max_prob, 6),
                "patchcore_score": round(pc_score, 6),
            })

            if (idx + 1) % 20 == 0 or (idx + 1) == len(samples):
                print(f"  Processed {idx + 1}/{len(samples)}")

        del clf_model, seg_model, pc_model, memory_bank
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        y = [r["y"] for r in records]
        good_r = [r for r in records if r["y"] == 0]
        unseen_good_r = [r for r in records if r["origin"] == "unseen_good"]
        train_pool_r = [r for r in records if r["origin"] == "train_pool"]
        def_r = [r for r in records if r["y"] == 1]

        rn_scores = [r["resnet_p_defective"] for r in records]
        sg_pct = [r["segformer_defect_pct"] for r in records]
        sg_top1 = [r["segformer_top1_prob"] for r in records]
        pc_scores = [r["patchcore_score"] for r in records]

        # Out-of-sample AUC for PatchCore (unseen_good vs defective)
        pc_oos_y = [r["y"] for r in unseen_good_r + def_r]
        pc_oos_s = [r["patchcore_score"] for r in unseen_good_r + def_r]

        cat_summary = {
            "class_mapping": class_mapping,
            "counts": {
                "total": len(records),
                "good_total": len(good_r),
                "good_unseen": len(unseen_good_r),
                "good_train_pool": len(train_pool_r),
                "defective": len(def_r),
            },
            "resnet18": {
                "roc_auc": round(float(roc_auc_score(y, rn_scores)), 4),
                "ap": round(float(average_precision_score(y, rn_scores)), 4),
                "good_p_def": summarize([r["resnet_p_defective"] for r in good_r]),
                "defective_p_def": summarize([r["resnet_p_defective"] for r in def_r]),
                "best_f1": best_f1_threshold(y, rn_scores, np.linspace(0.05, 0.95, 91)),
            },
            "segformer_b2": {
                "defect_pct_roc_auc": round(float(roc_auc_score(y, sg_pct)), 4),
                "top1_prob_roc_auc": round(float(roc_auc_score(y, sg_top1)), 4),
                "good_defect_pct": summarize([r["segformer_defect_pct"] for r in good_r]),
                "good_unseen_defect_pct": summarize([r["segformer_defect_pct"] for r in unseen_good_r]),
                "defective_defect_pct": summarize([r["segformer_defect_pct"] for r in def_r]),
                "good_top1_prob": summarize([r["segformer_top1_prob"] for r in good_r]),
                "defective_top1_prob": summarize([r["segformer_top1_prob"] for r in def_r]),
                "best_f1_defect_pct": best_f1_threshold(y, sg_pct, np.unique(np.concatenate([
                    np.linspace(0.0, 2.0, 41),
                    np.linspace(2.0, 20.0, 37),
                ]))),
                "best_f1_top1_prob": best_f1_threshold(y, sg_top1, np.linspace(0.001, 0.95, 96)),
            },
            "patchcore_resnet18": {
                "roc_auc_all_val": round(float(roc_auc_score(y, pc_scores)), 4),
                "roc_auc_unseen_good_vs_def": round(float(roc_auc_score(pc_oos_y, pc_oos_s)), 4) if unseen_good_r else None,
                "ap_all_val": round(float(average_precision_score(y, pc_scores)), 4),
                "good_all": summarize([r["patchcore_score"] for r in good_r]),
                "good_train_pool": summarize([r["patchcore_score"] for r in train_pool_r]),
                "good_unseen": summarize([r["patchcore_score"] for r in unseen_good_r]),
                "defective": summarize([r["patchcore_score"] for r in def_r]),
                "best_f1_all_val": best_f1_threshold(y, pc_scores, np.linspace(0.05, 1.5, 146)),
                "best_f1_unseen_vs_def": (
                    best_f1_threshold(pc_oos_y, pc_oos_s, np.linspace(0.05, 1.5, 146))
                    if unseen_good_r else None
                ),
            },
            "records": records,
        }

        output["categories"][category] = cat_summary

        print(f"  ResNet18 AUC={cat_summary['resnet18']['roc_auc']} | best F1={cat_summary['resnet18']['best_f1']}")
        print(f"  SegFormer defect_pct AUC={cat_summary['segformer_b2']['defect_pct_roc_auc']} | good med={cat_summary['segformer_b2']['good_defect_pct']['median']}% | def med={cat_summary['segformer_b2']['defective_defect_pct']['median']}%")
        print(f"  SegFormer top1_prob AUC={cat_summary['segformer_b2']['top1_prob_roc_auc']}")
        print(f"  PatchCore AUC(all)={cat_summary['patchcore_resnet18']['roc_auc_all_val']} | AUC(unseen)={cat_summary['patchcore_resnet18']['roc_auc_unseen_good_vs_def']}")
        print(f"  PatchCore train_pool med={cat_summary['patchcore_resnet18']['good_train_pool']['median']} | unseen_good med={cat_summary['patchcore_resnet18']['good_unseen']['median']} (max={cat_summary['patchcore_resnet18']['good_unseen']['max']}) | def med={cat_summary['patchcore_resnet18']['defective']['median']} (min={cat_summary['patchcore_resnet18']['defective']['min']})")

    out_path = PROJECT_ROOT / "results" / "combined_validation_metrics.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved validation profile to: {out_path}")


if __name__ == "__main__":
    main()
