#!/usr/bin/env python
"""
ml/eval_bottle_test.py
PHASE 4C: ONE-TIME HELD-OUT TEST EVALUATION FOR 'bottle' (Protocol B).
- Freezes PatchCore in registry.json before touching test data.
- Verifies checkpoint & manifest SHA-256 hashes and zero split overlap.
- Evaluates frozen U-Net v2 (Seed 42) and frozen PatchCore on 32 test images.
- Computes Rules A, B, C, D, Wilson 95% CIs, Bootstrap 95% CIs for AUROC,
  pixel-level Dice/IoU, area error, latency/VRAM, error gallery, and RESULTS.md.
"""

import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, cast

if sys.platform == "win32":
    try:
        if isinstance(sys.stdout, io.TextIOWrapper):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if isinstance(sys.stderr, io.TextIOWrapper):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from anomalib.models.image.patchcore.torch_model import PatchcoreModel
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torchvision.transforms.v2 import Compose, Normalize, Resize

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95% Wilson score confidence interval for a binomial proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z ** 2) / n
    center = (p + (z ** 2) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + ((z ** 2) / (4.0 * n ** 2)))
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_auroc_ci(y_true: np.ndarray, y_score: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[float, float]:
    """Stratified 95% bootstrap confidence interval for AUROC."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    aurocs = []
    for _ in range(n_boot):
        p_s = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_s = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_s, n_s])
        aurocs.append(float(roc_auc_score(y_true[idx], y_score[idx])))
    return (float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5)))


def apply_border_margin(arr: np.ndarray, margin: int = 4) -> np.ndarray:
    out = arr.copy()
    if margin > 0:
        out[:margin, :] = 0
        out[-margin:, :] = 0
        out[:, :margin] = 0
        out[:, -margin:] = 0
    return out


def filter_min_area(bin_mask: np.ndarray, min_area: int) -> np.ndarray:
    if min_area <= 0 or bin_mask.sum() == 0:
        return bin_mask
    mask_u8 = (bin_mask * 255).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(cast(Any, mask_u8), connectivity=8)
    filtered = np.zeros_like(bin_mask)
    for lbl in range(1, num_labels):
        if stats[lbl, cv2.CC_STAT_AREA] >= min_area:
            filtered[labels == lbl] = 1.0
    return filtered


def predict_unet_tta(model: torch.nn.Module, img_t: torch.Tensor, device: torch.device, use_amp: bool) -> np.ndarray:
    variants = [img_t, torch.flip(img_t, dims=[3]), torch.flip(img_t, dims=[2]), torch.flip(img_t, dims=[2, 3])]
    probs_sum: torch.Tensor | None = None
    with torch.no_grad():
        for i, var in enumerate(variants):
            var = var.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(var)
            probs = torch.sigmoid(logits).cpu()
            if i == 1:
                probs = torch.flip(probs, dims=[3])
            elif i == 2:
                probs = torch.flip(probs, dims=[2])
            elif i == 3:
                probs = torch.flip(probs, dims=[2, 3])
            probs_sum = probs if probs_sum is None else probs_sum + probs
    assert probs_sum is not None
    return (probs_sum / 4.0)[0, 0].numpy()


def compute_rule_metrics(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> dict[str, Any]:
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    return {
        "rule": name,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": float(prec),
        "precision_ci": wilson_ci(tp, tp + fp),
        "recall": float(rec),
        "recall_ci": wilson_ci(tp, tp + fn),
        "f1": float(f1),
        "far": float(far),
        "far_ci": wilson_ci(fp, fp + tn),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

    out_dir = PROJECT_ROOT / "ml/outputs/bottle/test_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    masks_dir = out_dir / "pred_masks"
    masks_dir.mkdir(parents=True, exist_ok=True)

    # ──────────────────────────────────────────────────────────────────────────
    # PART 0: FREEZE & INTEGRITY VERIFICATION
    # ──────────────────────────────────────────────────────────────────────────
    print("=" * 80)
    print("PHASE 4C PART 0: FREEZE & INTEGRITY VERIFICATION")
    print("=" * 80)

    reg_path = PROJECT_ROOT / "ml/models/registry.json"
    with open(reg_path, "r") as f:
        registry = json.load(f)

    unet_frozen_entry = next((e for e in registry if e.get("name") == "bottle_unet_v2_frozen"), None)
    assert unet_frozen_entry is not None, "bottle_unet_v2_frozen missing from registry.json!"

    unet_ckpt_path = Path(unet_frozen_entry["checkpoint_path"])
    unet_sha_actual = sha256_file(unet_ckpt_path)
    assert unet_sha_actual == unet_frozen_entry["checkpoint_sha256"], "U-Net checkpoint hash mismatch!"
    print(f"U-Net v2 Frozen verified : {unet_ckpt_path.name} | SHA-256 = {unet_sha_actual}")

    pc_ckpt_path = PROJECT_ROOT / "ml/outputs/bottle/patchcore/patchcore_model.ckpt"
    pc_sha_actual = sha256_file(pc_ckpt_path)

    # Add bottle_patchcore_frozen before touching test set
    registry = [e for e in registry if e.get("name") != "bottle_patchcore_frozen"]
    pc_frozen_entry = {
        "name": "bottle_patchcore_frozen",
        "status": "frozen_for_test_evaluation",
        "version": "1.0-anomalib-2.7.1-frozen",
        "category": "bottle",
        "protocol": "Protocol B custom split",
        "checkpoint_path": str(pc_ckpt_path),
        "checkpoint_sha256": pc_sha_actual,
        "image_level_threshold": 41.9223,
        "pixel_level_threshold": 38.4844,
        "border_margin_px": 4,
        "min_component_area": 100,
        "preprocessing_contract": {
            "color_space": "RGB",
            "image_size": [256, 256],
            "resize": "torchvision.transforms.v2.Resize((256, 256), antialias=True)",
            "center_crop": None,
            "normalization": {"scale": "1/255.0", "imagenet_mean": [0.485, 0.456, 0.406], "imagenet_std": [0.229, 0.224, 0.225]},
        },
    }
    registry.append(pc_frozen_entry)
    with open(reg_path, "w") as f:
        json.dump(registry, f, indent=2)
    print(f"PatchCore Frozen recorded: {pc_ckpt_path.name} | SHA-256 = {pc_sha_actual}")

    # Verify manifest SHA-256 hashes & zero overlap
    train_p = PROJECT_ROOT / "ml/manifests/manifest_bottle_train.csv"
    val_p = PROJECT_ROOT / "ml/manifests/manifest_bottle_val.csv"
    test_p = PROJECT_ROOT / "ml/manifests/manifest_bottle_test.csv"

    expected_hashes = unet_frozen_entry  # check against bottle_unet_v2 manifest_hashes
    v2_entry = next(e for e in registry if e.get("name") == "bottle_unet_v2")
    m_hashes = v2_entry["manifest_hashes"]
    assert sha256_file(train_p) == m_hashes["train_sha256"], "Train manifest hash mismatch!"
    assert sha256_file(val_p) == m_hashes["val_sha256"], "Val manifest hash mismatch!"
    assert sha256_file(test_p) == m_hashes["test_sha256"], "Test manifest hash mismatch!"

    df_train = pd.read_csv(train_p)
    df_val = pd.read_csv(val_p)
    df_test = pd.read_csv(test_p)
    s_tr = set(df_train["image_path"].astype(str))
    s_va = set(df_val["image_path"].astype(str))
    s_te = set(df_test["image_path"].astype(str))
    assert len(s_te & s_tr) == 0 and len(s_te & s_va) == 0, "Test split overlap detected!"
    print(f"Manifests verified (SHA-256 match, 0 test overlap): Train={len(df_train)}, Val={len(df_val)}, Test={len(df_test)}")

    # ──────────────────────────────────────────────────────────────────────────
    # PART 1: LOAD FROZEN MODELS & RUN ONE-TIME TEST EVALUATION
    # ──────────────────────────────────────────────────────────────────────────
    print("\n" + "=" * 80)
    print("PHASE 4C PART 1: ONE-TIME HELD-OUT TEST EVALUATION (32 IMAGES)")
    print("=" * 80)

    # Load U-Net v2 Frozen
    unet_ckpt = torch.load(unet_ckpt_path, map_location=device)
    unet_model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    unet_model.load_state_dict(unet_ckpt["model_state_dict"])
    unet_model.to(device).eval()

    # Load PatchCore Frozen
    pc_ckpt = torch.load(pc_ckpt_path, map_location=device)
    pc_model = PatchcoreModel(layers=("layer2", "layer3"), backbone="wide_resnet50_2", pre_trained=False, num_neighbors=9)
    pc_model.load_state_dict(pc_ckpt["model_state_dict"])
    pc_model.to(device).eval()

    unet_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    unet_std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    pc_transform = Compose([
        Resize((256, 256), antialias=True),
        Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    # GPU Warm-up (not timed)
    dummy = torch.randn(1, 3, 256, 256, device=device)
    for _ in range(3):
        _ = predict_unet_tta(unet_model, dummy.cpu(), device, use_amp)
        with torch.no_grad():
            _ = pc_model(dummy)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats(0)

    UNET_THR = 0.40
    PC_IMG_THR = 41.9223
    PC_PIX_THR = 38.4844
    MIN_AREA = 100
    MARGIN = 4

    records = []
    unet_probs_all, pc_amaps_all, vis_all, true_masks_all = [], [], [], []
    unet_times_ms, pc_times_ms, pipe_times_ms = [], [], []

    for idx, row in df_test.iterrows():
        img_path = Path(str(row["image_path"]))
        if not img_path.is_file():
            img_path = PROJECT_ROOT / str(row["image_path"])
        is_anom = int(row["is_anomaly"])
        dtype = str(row.get("defect_type", "good")) if is_anom == 1 else "good"

        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB")
            # U-Net preprocessing
            img_bil = img_rgb.resize((256, 256), Image.Resampling.BILINEAR)
            vis_arr = np.array(img_bil, dtype=np.float32) / 255.0
            unet_arr = (vis_arr - unet_mean) / unet_std
            unet_t = torch.from_numpy(unet_arr.transpose(2, 0, 1)).unsqueeze(0).float()

            # PatchCore preprocessing
            raw_t = torch.from_numpy(np.array(img_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)
            pc_t = pc_transform(raw_t).unsqueeze(0)

        # True mask
        mask_path = row.get("mask_path", None)
        if is_anom and mask_path is not None and str(mask_path).strip() and str(mask_path) != "nan":
            mp = Path(str(mask_path))
            if not mp.is_file():
                mp = PROJECT_ROOT / str(mask_path)
            with Image.open(mp) as m_img:
                m_l = m_img.convert("L").resize((256, 256), Image.Resampling.NEAREST)
                true_m = (np.array(m_l, dtype=np.float32) > 127).astype(np.float32)
        else:
            true_m = np.zeros((256, 256), dtype=np.float32)

        # Timed inference
        t_start_pipe = time.perf_counter()

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        unet_prob = predict_unet_tta(unet_model, unet_t, device, use_amp)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        unet_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        with torch.no_grad():
            pc_out = pc_model(pc_t.to(device))
            pc_score = float(pc_out.pred_score.cpu().item())
            pc_amap = pc_out.anomaly_map.squeeze().cpu().numpy()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        pc_ms = (time.perf_counter() - t1) * 1000.0
        pipe_ms = (time.perf_counter() - t_start_pipe) * 1000.0

        unet_times_ms.append(unet_ms)
        pc_times_ms.append(pc_ms)
        pipe_times_ms.append(pipe_ms)

        # Post-processing
        unet_pred = filter_min_area(apply_border_margin((unet_prob > UNET_THR).astype(np.float32), MARGIN), MIN_AREA)
        pc_pred = filter_min_area(apply_border_margin((pc_amap > PC_PIX_THR).astype(np.float32), MARGIN), MIN_AREA)
        true_marg = apply_border_margin(true_m, MARGIN)

        unet_max_p_int = float(unet_prob[MARGIN:-MARGIN, MARGIN:-MARGIN].max())
        flag_a = 1 if pc_score >= PC_IMG_THR else 0
        flag_b = 1 if unet_pred.sum() > 0 else 0
        flag_c = 1 if (flag_a or flag_b) else 0
        flag_d = 1 if (flag_a and flag_b) else 0

        true_area = int(true_marg.sum())
        unet_area = int(unet_pred.sum())
        pc_area = int(pc_pred.sum())

        def calc_seg(pred_m, gt_m):
            inter = float((pred_m * gt_m).sum())
            tot = float(pred_m.sum() + gt_m.sum())
            union = tot - inter
            d = (2.0 * inter / tot) if tot > 0 else (1.0 if pred_m.sum() == 0 else 0.0)
            j = (inter / union) if union > 0 else (1.0 if pred_m.sum() == 0 else 0.0)
            return d, j

        if is_anom == 1:
            u_dice, u_iou = calc_seg(unet_pred, true_marg)
            p_dice, p_iou = calc_seg(pc_pred, true_marg)
        else:
            u_dice, u_iou, p_dice, p_iou = np.nan, np.nan, np.nan, np.nan

        # Save predicted masks
        stem = f"{dtype}_{img_path.stem}"
        Image.fromarray((unet_pred * 255).astype(np.uint8)).save(masks_dir / f"{stem}_unet.png")
        Image.fromarray((pc_pred * 255).astype(np.uint8)).save(masks_dir / f"{stem}_patchcore.png")

        unet_probs_all.append(unet_prob)
        pc_amaps_all.append(pc_amap)
        vis_all.append(vis_arr)
        true_masks_all.append(true_m)

        records.append({
            "filename": img_path.name,
            "defect_type": dtype,
            "is_anomaly": is_anom,
            "pc_score": round(pc_score, 4),
            "unet_max_prob_int": round(unet_max_p_int, 4),
            "rule_A_patchcore": flag_a,
            "rule_B_unet": flag_b,
            "rule_C_or": flag_c,
            "rule_D_and": flag_d,
            "true_area": true_area,
            "unet_pred_area": unet_area,
            "unet_area_abs_err": abs(unet_area - true_area) if is_anom else 0,
            "unet_area_ratio": round(unet_area / true_area, 4) if (is_anom and true_area > 0) else np.nan,
            "pc_pred_area": pc_area,
            "pc_area_abs_err": abs(pc_area - true_area) if is_anom else 0,
            "pc_area_ratio": round(pc_area / true_area, 4) if (is_anom and true_area > 0) else np.nan,
            "unet_dice": round(u_dice, 4) if not np.isnan(u_dice) else np.nan,
            "unet_iou": round(u_iou, 4) if not np.isnan(u_iou) else np.nan,
            "pc_dice": round(p_dice, 4) if not np.isnan(p_dice) else np.nan,
            "pc_iou": round(p_iou, 4) if not np.isnan(p_iou) else np.nan,
            "relative_path": str(row["image_path"]),
        })

    peak_vram_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    res_df = pd.DataFrame(records)
    res_df.to_csv(out_dir / "test_per_image_results.csv", index=False)
    np.savez_compressed(
        out_dir / "test_maps.npz",
        unet_probs=np.stack(unet_probs_all, axis=0),
        pc_amaps=np.stack(pc_amaps_all, axis=0),
    )

    # 2. Image-level metrics for Rules A, B, C, D + AUROCs
    y_true = res_df["is_anomaly"].to_numpy()
    pc_scores_arr = res_df["pc_score"].to_numpy()
    unet_scores_arr = res_df["unet_max_prob_int"].to_numpy()

    pc_auroc = float(roc_auc_score(y_true, pc_scores_arr))
    pc_auroc_ci = bootstrap_auroc_ci(y_true, pc_scores_arr)
    unet_auroc = float(roc_auc_score(y_true, unet_scores_arr))
    unet_auroc_ci = bootstrap_auroc_ci(y_true, unet_scores_arr)

    rules = [
        compute_rule_metrics(y_true, res_df["rule_A_patchcore"].to_numpy(), "Rule A (PatchCore only)"),
        compute_rule_metrics(y_true, res_df["rule_B_unet"].to_numpy(), "Rule B (U-Net only)"),
        compute_rule_metrics(y_true, res_df["rule_C_or"].to_numpy(), "Rule C (Either OR)"),
        compute_rule_metrics(y_true, res_df["rule_D_and"].to_numpy(), "Rule D (Both AND)"),
    ]

    print("\n--- IMAGE-LEVEL TEST RESULTS (N=32: 20 normal, 12 defective) ---")
    print(f"PatchCore AUROC : {pc_auroc:.4f} (95% Bootstrap CI: [{pc_auroc_ci[0]:.4f}, {pc_auroc_ci[1]:.4f}])")
    print(f"U-Net MaxP AUROC: {unet_auroc:.4f} (95% Bootstrap CI: [{unet_auroc_ci[0]:.4f}, {unet_auroc_ci[1]:.4f}])\n")
    for rm in rules:
        print(f"{rm['rule']:<24} | TP={rm['tp']:2d} FP={rm['fp']:2d} TN={rm['tn']:2d} FN={rm['fn']:2d} | "
              f"Prec={rm['precision']:.4f} {tuple(round(x,3) for x in rm['precision_ci'])} | "
              f"Rec={rm['recall']:.4f} {tuple(round(x,3) for x in rm['recall_ci'])} | "
              f"F1={rm['f1']:.4f} | FAR={rm['far']:.4f} {tuple(round(x,3) for x in rm['far_ci'])}")

    # 3. Pixel-level metrics (12 defective images)
    def_df = res_df[res_df["is_anomaly"] == 1].copy()
    print("\n--- PIXEL-LEVEL TEST RESULTS (12 DEFECTIVE IMAGES) ---")
    print(def_df[["defect_type", "filename", "true_area", "unet_pred_area", "unet_area_ratio", "unet_dice", "unet_iou", "pc_pred_area", "pc_area_ratio", "pc_dice", "pc_iou"]].to_string(index=False))

    u_empty = int((def_df["unet_pred_area"] == 0).sum())
    p_empty = int((def_df["pc_pred_area"] == 0).sum())
    print(f"\nU-Net Overall    : Dice = {def_df['unet_dice'].mean():.4f} +/- {def_df['unet_dice'].std(ddof=0):.4f} | "
          f"IoU = {def_df['unet_iou'].mean():.4f} +/- {def_df['unet_iou'].std(ddof=0):.4f} | Empty = {u_empty}/12")
    print(f"PatchCore Overall: Dice = {def_df['pc_dice'].mean():.4f} +/- {def_df['pc_dice'].std(ddof=0):.4f} | "
          f"IoU = {def_df['pc_iou'].mean():.4f} +/- {def_df['pc_iou'].std(ddof=0):.4f} | Empty = {p_empty}/12")

    print("\nPer-Defect-Type Test Means:")
    per_dt_summary = {}
    for dt in ["broken_large", "broken_small", "contamination"]:
        sub = def_df[def_df["defect_type"] == dt]
        per_dt_summary[dt] = {
            "unet_dice": float(sub["unet_dice"].mean()),
            "unet_iou": float(sub["unet_iou"].mean()),
            "pc_dice": float(sub["pc_dice"].mean()),
            "pc_iou": float(sub["pc_iou"].mean()),
        }
        print(f"  {dt:<14} (n={len(sub)}): U-Net Dice={per_dt_summary[dt]['unet_dice']:.4f} IoU={per_dt_summary[dt]['unet_iou']:.4f} | "
              f"PatchCore Dice={per_dt_summary[dt]['pc_dice']:.4f} IoU={per_dt_summary[dt]['pc_iou']:.4f}")

    # 4. System Metrics
    print("\n--- SYSTEM METRICS (POST WARM-UP, N=32) ---")
    print(f"  U-Net (4-view TTA) : {np.mean(unet_times_ms):.2f} ms/img (std={np.std(unet_times_ms):.2f} ms)")
    print(f"  PatchCore          : {np.mean(pc_times_ms):.2f} ms/img (std={np.std(pc_times_ms):.2f} ms)")
    print(f"  Full Pipeline      : {np.mean(pipe_times_ms):.2f} ms/img (std={np.std(pipe_times_ms):.2f} ms)")
    print(f"  Peak GPU VRAM      : {peak_vram_mib:.1f} MiB")

    # 5. Error Analysis & Gallery
    err_indices = []
    for i, r in res_df.iterrows():
        img_err = (r["rule_A_patchcore"] != r["is_anomaly"]) or (r["rule_B_unet"] != r["is_anomaly"])
        seg_err = (r["is_anomaly"] == 1) and ((r["unet_dice"] < 0.70) or (r["pc_dice"] < 0.70))
        if img_err or seg_err:
            err_indices.append(int(i))

    print(f"\n--- ERROR ANALYSIS (Image mismatch OR Defective Dice < 0.70): {len(err_indices)} images ---")
    for idx in err_indices:
        r = res_df.iloc[idx]
        print(f"  - {r['defect_type']}/{r['filename']}: is_anom={r['is_anomaly']}, "
              f"RuleA={r['rule_A_patchcore']} (score={r['pc_score']:.2f}), "
              f"RuleB={r['rule_B_unet']} (maxP={r['unet_max_prob_int']:.3f}), "
              f"U-Net Dice={r['unet_dice']}, PC Dice={r['pc_dice']}")

    gal_path = out_dir / "error_gallery.png"
    plot_idxs = err_indices if len(err_indices) > 0 else list(def_df.sort_values("unet_dice").index[:3])
    fig, axes = plt.subplots(len(plot_idxs), 5, figsize=(19, 3.5 * len(plot_idxs)))
    if len(plot_idxs) == 1:
        axes = axes[np.newaxis, :]
    for row_i, idx in enumerate(plot_idxs):
        r = res_df.iloc[idx]
        vis = vis_all[idx]
        gt = true_masks_all[idx]
        u_prob = unet_probs_all[idx]
        p_map = pc_amaps_all[idx]
        u_pred = filter_min_area(apply_border_margin((u_prob > UNET_THR).astype(np.float32), MARGIN), MIN_AREA)
        p_pred = filter_min_area(apply_border_margin((p_map > PC_PIX_THR).astype(np.float32), MARGIN), MIN_AREA)

        axes[row_i, 0].imshow(vis)
        axes[row_i, 0].set_title(f"{r['defect_type']}/{r['filename']}\nPC={r['pc_score']:.1f} | U_P={r['unet_max_prob_int']:.2f}", fontsize=9)
        axes[row_i, 0].axis("off")

        axes[row_i, 1].imshow(gt, cmap="gray")
        axes[row_i, 1].set_title(f"True Mask (area={int(r['true_area'])})", fontsize=9)
        axes[row_i, 1].axis("off")

        axes[row_i, 2].imshow(u_prob, cmap="magma", vmin=0, vmax=1)
        axes[row_i, 2].imshow(u_pred, cmap="Greens", alpha=0.35)
        axes[row_i, 2].set_title(f"U-Net Prob+Mask\nDice={r['unet_dice']}", fontsize=9)
        axes[row_i, 2].axis("off")

        axes[row_i, 3].imshow(p_map, cmap="jet")
        axes[row_i, 3].set_title(f"PatchCore Heatmap\nmax={p_map.max():.1f}", fontsize=9)
        axes[row_i, 3].axis("off")

        ov = vis.copy()
        ov[p_pred > 0] = ov[p_pred > 0] * 0.4 + np.array([1.0, 0.5, 0.0]) * 0.6
        axes[row_i, 4].imshow(ov)
        axes[row_i, 4].set_title(f"PatchCore Mask\nDice={r['pc_dice']}", fontsize=9)
        axes[row_i, 4].axis("off")

    fig.suptitle("Phase 4C Test Error & Low-Dice Gallery (Dice < 0.70 or Image Mismatch)", fontsize=13, weight="bold")
    plt.tight_layout(rect=[0, 0.01, 1, 0.98])
    plt.savefig(gal_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved error gallery -> {gal_path}")

    # Update registry.json with test metrics (preserve all prior entries)
    test_summary = {
        "n_test": int(len(res_df)),
        "n_normal": int((y_true == 0).sum()),
        "n_defective": int((y_true == 1).sum()),
        "patchcore_auroc": pc_auroc,
        "patchcore_auroc_ci95": list(pc_auroc_ci),
        "unet_auroc": unet_auroc,
        "unet_auroc_ci95": list(unet_auroc_ci),
        "rules": rules,
        "unet_pixel_dice_mean": float(def_df["unet_dice"].mean()),
        "unet_pixel_dice_std": float(def_df["unet_dice"].std(ddof=0)),
        "unet_pixel_iou_mean": float(def_df["unet_iou"].mean()),
        "unet_empty_preds": u_empty,
        "patchcore_pixel_dice_mean": float(def_df["pc_dice"].mean()),
        "patchcore_pixel_dice_std": float(def_df["pc_dice"].std(ddof=0)),
        "patchcore_pixel_iou_mean": float(def_df["pc_iou"].mean()),
        "patchcore_empty_preds": p_empty,
        "per_defect_type": per_dt_summary,
        "system": {
            "unet_ms_per_img": float(np.mean(unet_times_ms)),
            "patchcore_ms_per_img": float(np.mean(pc_times_ms)),
            "pipeline_ms_per_img": float(np.mean(pipe_times_ms)),
            "peak_vram_mib": float(peak_vram_mib),
        },
    }
    for entry in registry:
        if entry.get("name") == "bottle_unet_v2_frozen":
            entry["test_evaluation"] = {
                "rule_B_metrics": rules[1],
                "auroc": unet_auroc,
                "auroc_ci95": list(unet_auroc_ci),
                "pixel_dice_mean": float(def_df["unet_dice"].mean()),
                "pixel_dice_std": float(def_df["unet_dice"].std(ddof=0)),
                "pixel_iou_mean": float(def_df["unet_iou"].mean()),
                "empty_preds": u_empty,
                "per_defect_type": {k: {"dice": v["unet_dice"], "iou": v["unet_iou"]} for k, v in per_dt_summary.items()},
                "ms_per_img": float(np.mean(unet_times_ms)),
            }
        elif entry.get("name") == "bottle_patchcore_frozen":
            entry["test_evaluation"] = {
                "rule_A_metrics": rules[0],
                "auroc": pc_auroc,
                "auroc_ci95": list(pc_auroc_ci),
                "pixel_dice_mean": float(def_df["pc_dice"].mean()),
                "pixel_dice_std": float(def_df["pc_dice"].std(ddof=0)),
                "pixel_iou_mean": float(def_df["pc_iou"].mean()),
                "empty_preds": p_empty,
                "per_defect_type": {k: {"dice": v["pc_dice"], "iou": v["pc_iou"]} for k, v in per_dt_summary.items()},
                "ms_per_img": float(np.mean(pc_times_ms)),
            }
    with open(reg_path, "w") as f:
        json.dump(registry, f, indent=2)
    with open(out_dir / "test_summary.json", "w") as f:
        json.dump(test_summary, f, indent=2)
    print(f"Updated registry.json and saved {out_dir / 'test_summary.json'}.")


if __name__ == "__main__":
    main()
