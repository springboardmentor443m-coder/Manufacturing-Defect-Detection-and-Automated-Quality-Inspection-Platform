#!/usr/bin/env python
"""
ml/train/bottle_patchcore.py
Phase 4B Part 2: Build and validate PatchCore for 'bottle' using anomalib 2.7.1.

Protocol B & Validation-Only Rules:
  1. Fit ONLY on normal images in manifest_bottle_train.csv (178 images).
     No defective images and no masks during fitting.
  2. Settings: wide_resnet50_2, layers=("layer2", "layer3"), coreset_sampling_ratio=0.1,
     input 256x256 with NO center crop, num_neighbors=9.
  3. Evaluate on manifest_bottle_val.csv (43 images: 31 normal, 12 defective).
  4. Tune image-level threshold and pixel-level threshold + min_area (with 4px border margin)
     on validation ONLY.
  5. Test manifest is NEVER used for tuning or metrics (only a 2-image smoke check).
"""

import argparse
import hashlib
import io
import json
import random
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

import anomalib
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms.v2 import Compose, Normalize, Resize

from anomalib.models.image.patchcore.torch_model import PatchcoreModel

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class BottlePatchcoreDataset(Dataset):
    """Manifest-driven dataset for PatchCore (Protocol B, no auto-splitting)."""

    def __init__(self, manifest_path: Path, image_size: int = 256, normal_only: bool = False):
        df = pd.read_csv(manifest_path)
        if normal_only:
            df = df[df["is_anomaly"] == 0].reset_index(drop=True)
        self.df = df
        self.image_size = image_size
        # Match anomalib Patchcore.configure_pre_processor(image_size=(256,256), center_crop_size=None)
        self.transform = Compose([
            Resize((image_size, image_size), antialias=True),
            Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        img_path = Path(str(row["image_path"]))
        if not img_path.is_file():
            img_path = PROJECT_ROOT / str(row["image_path"])

        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB")
            img_vis = img_rgb.resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            vis_arr = np.array(img_vis, dtype=np.float32) / 255.0
            # Convert to [C, H, W] float tensor in [0, 1] before torchvision v2 Resize+Normalize
            raw_t = torch.from_numpy(np.array(img_rgb, dtype=np.float32).transpose(2, 0, 1) / 255.0)
            img_t = self.transform(raw_t)

        is_anomaly = int(row["is_anomaly"])
        mask_path = row.get("mask_path", None)
        if is_anomaly and mask_path is not None and str(mask_path).strip() and str(mask_path) != "nan":
            mp = Path(str(mask_path))
            if not mp.is_file():
                mp = PROJECT_ROOT / str(mask_path)
            with Image.open(mp) as m_img:
                m_l = m_img.convert("L").resize((self.image_size, self.image_size), Image.Resampling.NEAREST)
                mask_arr = (np.array(m_l, dtype=np.float32) > 127).astype(np.float32)
        else:
            mask_arr = np.zeros((self.image_size, self.image_size), dtype=np.float32)

        defect_type = str(row.get("defect_type", "good")) if is_anomaly == 1 else "good"
        return img_t, vis_arr, mask_arr, is_anomaly, img_path.name, str(row["image_path"]), defect_type


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    vis = np.stack([b[1] for b in batch], axis=0)
    masks = np.stack([b[2] for b in batch], axis=0)
    labels = [b[3] for b in batch]
    fnames = [b[4] for b in batch]
    rel_paths = [b[5] for b in batch]
    dtypes = [b[6] for b in batch]
    return imgs, vis, masks, labels, fnames, rel_paths, dtypes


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


def eval_pixel_metrics(amaps: list[np.ndarray], masks: list[np.ndarray], labels: list[int],
                       thr: float, min_area: int, margin: int = 4) -> dict[str, Any]:
    dices = []
    ious = []
    fps = 0
    n_norm = 0
    empty_preds = 0
    for amap, mask, lbl in zip(amaps, masks, labels):
        pred_bin = (amap > thr).astype(np.float32)
        pred_filt = filter_min_area(apply_border_margin(pred_bin, margin), min_area)
        if lbl == 1:
            true_m = apply_border_margin(mask, margin)
            inter = float((pred_filt * true_m).sum())
            tot = float(pred_filt.sum() + true_m.sum())
            union = tot - inter
            dice = (2.0 * inter / tot) if tot > 0 else (1.0 if pred_filt.sum() == 0 else 0.0)
            iou = (inter / union) if union > 0 else (1.0 if pred_filt.sum() == 0 else 0.0)
            dices.append(dice)
            ious.append(iou)
            if pred_filt.sum() == 0:
                empty_preds += 1
        else:
            n_norm += 1
            if pred_filt.sum() > 0:
                fps += 1
    mean_dice = float(np.mean(dices))
    mean_iou = float(np.mean(ious))
    fp_rate = float(fps / n_norm) if n_norm > 0 else 0.0
    score = mean_dice - 0.5 * fp_rate
    return {
        "dice": mean_dice,
        "iou": mean_iou,
        "fp_rate": fp_rate,
        "fps": fps,
        "empty_preds": empty_preds,
        "score": score,
    }


def save_galleries(out_dir: Path, vis_imgs: list[np.ndarray], masks: list[np.ndarray],
                   amaps: list[np.ndarray], labels: list[int], scores: list[float],
                   fnames: list[str], dtypes: list[str], pix_thr: float, min_area: int, margin: int = 4):
    gal_dir = out_dir / "gallery"
    gal_dir.mkdir(parents=True, exist_ok=True)

    # Normalize heatmaps globally across val set for consistent visual display
    vmin = float(min(a.min() for a in amaps))
    vmax = float(max(a.max() for a in amaps))

    # 1. Defective gallery (12 images)
    def_idx = [i for i, l in enumerate(labels) if l == 1]
    fig, axes = plt.subplots(len(def_idx), 4, figsize=(16, 3.4 * len(def_idx)))
    for row_i, idx in enumerate(def_idx):
        vis = vis_imgs[idx]
        true_m = masks[idx]
        amap = amaps[idx]
        pred_filt = filter_min_area(apply_border_margin((amap > pix_thr).astype(np.float32), margin), min_area)
        true_marg = apply_border_margin(true_m, margin)
        inter = float((pred_filt * true_marg).sum())
        tot = float(pred_filt.sum() + true_marg.sum())
        dice = (2.0 * inter / tot) if tot > 0 else 0.0

        axes[row_i, 0].imshow(vis)
        axes[row_i, 0].set_title(f"{dtypes[idx]}/{fnames[idx]}\nScore={scores[idx]:.2f}", fontsize=9)
        axes[row_i, 0].axis("off")

        axes[row_i, 1].imshow(true_m, cmap="gray")
        axes[row_i, 1].set_title(f"True Mask (area={int(true_marg.sum())})", fontsize=9)
        axes[row_i, 1].axis("off")

        im = axes[row_i, 2].imshow(amap, cmap="jet", vmin=vmin, vmax=vmax)
        axes[row_i, 2].set_title(f"Anomaly Map (max={amap.max():.2f})", fontsize=9)
        axes[row_i, 2].axis("off")
        fig.colorbar(im, ax=axes[row_i, 2], fraction=0.046, pad=0.04)

        overlay = vis.copy()
        overlay[pred_filt > 0] = overlay[pred_filt > 0] * 0.4 + np.array([0.0, 1.0, 0.0]) * 0.6
        # Draw true mask contour in red
        contours, _ = cv2.findContours((true_marg > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        overlay_u8 = (overlay * 255).astype(np.uint8)
        cv2.drawContours(overlay_u8, contours, -1, (255, 0, 0), 1)
        axes[row_i, 3].imshow(overlay_u8)
        axes[row_i, 3].set_title(f"Pred Overlay (Dice={dice:.3f})", fontsize=9)
        axes[row_i, 3].axis("off")

    fig.suptitle("PatchCore Validation Gallery: 12 Defective Images (Red=GT, Green=Pred)", fontsize=13, weight="bold")
    plt.tight_layout(rect=[0, 0.01, 1, 0.99])
    def_path = gal_dir / "defective_gallery.png"
    plt.savefig(def_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    # 2. Top 3 highest-scoring normal images
    norm_idx = [i for i, l in enumerate(labels) if l == 0]
    norm_idx.sort(key=lambda i: scores[i], reverse=True)
    top3 = norm_idx[:3]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for row_i, idx in enumerate(top3):
        vis = vis_imgs[idx]
        amap = amaps[idx]
        pred_filt = filter_min_area(apply_border_margin((amap > pix_thr).astype(np.float32), margin), min_area)

        axes[row_i, 0].imshow(vis)
        axes[row_i, 0].set_title(f"Normal: {fnames[idx]}\nScore={scores[idx]:.2f}", fontsize=9)
        axes[row_i, 0].axis("off")

        im = axes[row_i, 1].imshow(amap, cmap="jet", vmin=vmin, vmax=vmax)
        axes[row_i, 1].set_title(f"Anomaly Map (max={amap.max():.2f})", fontsize=9)
        axes[row_i, 1].axis("off")
        fig.colorbar(im, ax=axes[row_i, 1], fraction=0.046, pad=0.04)

        overlay = vis.copy()
        overlay[pred_filt > 0] = overlay[pred_filt > 0] * 0.4 + np.array([1.0, 0.0, 0.0]) * 0.6
        axes[row_i, 2].imshow(overlay)
        axes[row_i, 2].set_title(f"Pred Overlay (Pred px={int(pred_filt.sum())})", fontsize=9)
        axes[row_i, 2].axis("off")

    fig.suptitle("PatchCore Validation Gallery: Top 3 Highest-Scoring Normal Images", fontsize=13, weight="bold")
    plt.tight_layout(rect=[0, 0.02, 1, 0.97])
    norm_path = gal_dir / "normal_top3_gallery.png"
    plt.savefig(norm_path, dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved galleries:\n  - {def_path}\n  - {norm_path}")


def main():
    parser = argparse.ArgumentParser(description="PatchCore Training & Validation (Protocol B)")
    parser.add_argument("--category", type=str, default="bottle", help="MVTec category name (e.g. bottle, metal_nut)")
    args = parser.parse_args()
    category = args.category

    seed = 42
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = PROJECT_ROOT / f"ml/outputs/{category}/patchcore"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_manifest = PROJECT_ROOT / f"ml/manifests/manifest_{category}_train.csv"
    val_manifest = PROJECT_ROOT / f"ml/manifests/manifest_{category}_val.csv"
    test_manifest = PROJECT_ROOT / f"ml/manifests/manifest_{category}_test.csv"

    train_hash = sha256_file(train_manifest)
    val_hash = sha256_file(val_manifest)
    test_hash = sha256_file(test_manifest)

    print("=" * 75)
    print(f"PHASE 4B/4D: PATCHCORE BUILD & VALIDATION ({category.upper()})")
    print(f"  anomalib version : {anomalib.__version__}")
    print(f"  torch version    : {torch.__version__} (CUDA={torch.cuda.is_available()})")
    print(f"  device           : {device}")
    print("=" * 75)

    # 1. Fit ONLY on normal images in manifest_<category>_train.csv
    train_ds = BottlePatchcoreDataset(train_manifest, image_size=256, normal_only=True)
    print(f"Normal training images loaded from {train_manifest.name}: {len(train_ds)}")
    assert len(train_ds) > 0, "No normal training images found!"

    batch_size = 8
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    backbone = "wide_resnet50_2"
    layers = ("layer2", "layer3")
    coreset_ratio = 0.1
    num_neighbors = 9

    model = PatchcoreModel(
        layers=layers,
        backbone=backbone,
        pre_trained=True,
        num_neighbors=num_neighbors,
    ).to(device)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(0)

    t0 = time.time()
    model.train()
    with torch.no_grad():
        for imgs, _, _, labels, _, _, _ in train_loader:
            assert all(l == 0 for l in labels), "Defective image found in PatchCore training!"
            _ = model(imgs.to(device))

    print(f"Feature extraction complete in {time.time() - t0:.1f}s. Running KCenterGreedy coreset (ratio={coreset_ratio})...")
    t_core = time.time()
    model.subsample_embedding(sampling_ratio=coreset_ratio)
    fit_time_s = time.time() - t0
    peak_vram_mib = torch.cuda.max_memory_allocated(0) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    print(f"Coreset subsampling complete in {time.time() - t_core:.1f}s | Memory bank shape: {tuple(model.memory_bank.shape)} | Peak VRAM: {peak_vram_mib:.1f} MiB")

    # Save model checkpoint
    ckpt_path = out_dir / "patchcore_model.ckpt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "backbone": backbone,
        "layers": list(layers),
        "coreset_sampling_ratio": coreset_ratio,
        "num_neighbors": num_neighbors,
        "image_size": 256,
        "center_crop": None,
        "seed": seed,
    }, ckpt_path)
    print(f"Saved PatchCore model -> {ckpt_path}")

    # 2. Inference on validation manifest (43 images: 31 normal, 12 defective)
    val_ds = BottlePatchcoreDataset(val_manifest, image_size=256, normal_only=False)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_fn)
    print(f"\nRunning validation inference on {len(val_ds)} images...")

    model.eval()
    val_vis, val_masks, val_amaps = [], [], []
    val_labels, val_scores, val_fnames, val_paths, val_dtypes = [], [], [], [], []

    with torch.no_grad():
        for imgs, vis, masks, labels, fnames, rel_paths, dtypes in val_loader:
            out = model(imgs.to(device))
            scores_b = out.pred_score.cpu().numpy()
            amaps_b = out.anomaly_map.squeeze(1).cpu().numpy()
            for i in range(len(labels)):
                val_vis.append(vis[i])
                val_masks.append(masks[i])
                val_amaps.append(amaps_b[i])
                val_labels.append(labels[i])
                val_scores.append(float(scores_b[i]))
                val_fnames.append(fnames[i])
                val_paths.append(rel_paths[i])
                val_dtypes.append(dtypes[i])

    # Save per-image anomaly scores and maps
    val_df_out = pd.DataFrame({
        "filename": val_fnames,
        "defect_type": val_dtypes,
        "is_anomaly": val_labels,
        "anomaly_score": val_scores,
        "amap_min": [float(a.min()) for a in val_amaps],
        "amap_max": [float(a.max()) for a in val_amaps],
        "relative_path": val_paths,
    })
    val_scores_csv = out_dir / "val_scores.csv"
    val_df_out.to_csv(val_scores_csv, index=False)
    np.savez_compressed(out_dir / "val_anomaly_maps.npz", anomaly_maps=np.stack(val_amaps, axis=0))

    # 3(a). Tune image-level score threshold on validation only
    y_true = np.array(val_labels)
    y_scores = np.array(val_scores)
    img_auroc = float(roc_auc_score(y_true, y_scores))

    # Sweep midpoints between sorted unique scores to maximize F1 (tie-break: higher margin / fewer FP)
    uniq = np.sort(np.unique(y_scores))
    cand_thrs = (uniq[:-1] + uniq[1:]) / 2.0
    best_img_res: dict[str, Any] = {"f1": -1.0}
    for t in cand_thrs:
        y_pred = (y_scores >= t).astype(int)
        prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
        fp_cnt = int(((y_pred == 1) & (y_true == 0)).sum())
        fn_cnt = int(((y_pred == 0) & (y_true == 1)).sum())
        if (f1 > best_img_res["f1"]) or (f1 == best_img_res["f1"] and fp_cnt < best_img_res.get("fp", 999)):
            best_img_res = {
                "thr": float(t),
                "precision": float(prec),
                "recall": float(rec),
                "f1": float(f1),
                "fp": fp_cnt,
                "fn": fn_cnt,
            }

    n_def_val = int((y_true == 1).sum())
    n_norm_val = int((y_true == 0).sum())
    print("\n=== IMAGE-LEVEL VALIDATION DETECTION (NOTE: scores are uncalibrated NN distances) ===")
    print(f"  Image AUROC      : {img_auroc:.4f}")
    print(f"  Chosen Threshold : {best_img_res['thr']:.4f}")
    print(f"  Precision / Rec  : {best_img_res['precision']:.4f} / {best_img_res['recall']:.4f}")
    print(f"  F1 Score         : {best_img_res['f1']:.4f}")
    print(f"  Misses (FN)      : {best_img_res['fn']} / {n_def_val} defective")
    print(f"  False Alarms (FP): {best_img_res['fp']} / {n_norm_val} normal")

    # Identify missed defective / flagged normal images at image-level
    y_pred_best = (y_scores >= best_img_res["thr"]).astype(int)
    img_misses = [f"{val_dtypes[i]}/{val_fnames[i]} (score={val_scores[i]:.2f})"
                  for i in range(len(val_labels)) if val_labels[i] == 1 and y_pred_best[i] == 0]
    img_fps = [f"{val_fnames[i]} (score={val_scores[i]:.2f})"
               for i in range(len(val_labels)) if val_labels[i] == 0 and y_pred_best[i] == 1]
    print(f"  Image-level Misses       : {img_misses if img_misses else 'None'}")
    print(f"  Image-level False Alarms : {img_fps if img_fps else 'None'}")

    # 3(b). Tune pixel-level threshold + min_area (with 4px border margin) on validation only
    all_vals = np.concatenate([a[4:-4, 4:-4].ravel() for a in val_amaps])
    norm_maxes = [float(a[4:-4, 4:-4].max()) for a, l in zip(val_amaps, val_labels) if l == 0]
    p_lo = float(np.quantile(all_vals, 0.80))
    p_hi = float(np.quantile(all_vals, 0.998))
    pix_thrs = np.unique(np.round(np.concatenate([
        np.linspace(p_lo, p_hi, 25),
        np.array(norm_maxes),
    ]), 4))
    min_areas = [100, 150, 200, 250]

    best_pix: dict[str, Any] = {"score": -float("inf")}
    for pt in pix_thrs:
        for ma in min_areas:
            m = eval_pixel_metrics(val_amaps, val_masks, val_labels, float(pt), ma, margin=4)
            if m["score"] > best_pix["score"]:
                best_pix = {**m, "thr": float(pt), "min_area": ma}

    print(f"\n=== PIXEL-LEVEL VALIDATION SEGMENTATION (4px margin + CC filter; N={n_def_val} defective -> noisy!) ===")
    print(f"  Tuned Pixel Thr  : {best_pix['thr']:.4f} | Min Area: {best_pix['min_area']} px")
    print(f"  Defective Dice   : {best_pix['dice']:.4f} | IoU: {best_pix['iou']:.4f}")
    print(f"  Normal FP Rate   : {best_pix['fp_rate']:.4f} ({best_pix['fps']}/{n_norm_val})")
    print(f"  Empty Preds      : {best_pix['empty_preds']} / {n_def_val}")

    # Per-defect-type pixel & image breakdown (dynamically discovered)
    defect_types_discovered = sorted({d for d, l in zip(val_dtypes, val_labels) if l == 1})
    per_defect = {}
    print(f"\nPer-Defect-Type Breakdown (Validation, N={n_def_val} defective, metrics are noisy):")
    for dt in defect_types_discovered:
        idxs = [i for i, d in enumerate(val_dtypes) if d == dt]
        dices_dt, ious_dt = [], []
        img_hits = 0
        for idx in idxs:
            pred_filt = filter_min_area(
                apply_border_margin((val_amaps[idx] > best_pix["thr"]).astype(np.float32), 4),
                best_pix["min_area"],
            )
            true_m = apply_border_margin(val_masks[idx], 4)
            inter = float((pred_filt * true_m).sum())
            tot = float(pred_filt.sum() + true_m.sum())
            union = tot - inter
            dices_dt.append((2.0 * inter / tot) if tot > 0 else 0.0)
            ious_dt.append((inter / union) if union > 0 else 0.0)
            if y_pred_best[idx] == 1:
                img_hits += 1
        per_defect[dt] = {
            "n_images": len(idxs),
            "mean_dice": float(np.mean(dices_dt)),
            "mean_iou": float(np.mean(ious_dt)),
            "image_recall": float(img_hits / len(idxs)),
        }
        print(f"  - {dt:<14} (n={len(idxs)}): Pixel Dice={per_defect[dt]['mean_dice']:.4f}, "
              f"IoU={per_defect[dt]['mean_iou']:.4f}, Img Recall={img_hits}/{len(idxs)}")

    # Save galleries
    save_galleries(
        out_dir, val_vis, val_masks, val_amaps, val_labels, val_scores,
        val_fnames, val_dtypes, best_pix["thr"], best_pix["min_area"], margin=4,
    )

    # 4. 2-Image Test Smoke Check (NO METRICS)
    test_ds = BottlePatchcoreDataset(test_manifest, image_size=256, normal_only=False)
    smoke_dir = out_dir / "test_smoke"
    smoke_dir.mkdir(parents=True, exist_ok=True)
    print("\n-- 2-Image Test Smoke Check (No Metrics Recorded) --")
    with torch.no_grad():
        for i in range(min(2, len(test_ds))):
            img_t, vis, _, _, fname, _, _ = test_ds[i]
            out = model(img_t.unsqueeze(0).to(device))
            amap = out.anomaly_map.squeeze().cpu().numpy()
            pred_filt = filter_min_area(apply_border_margin((amap > best_pix["thr"]).astype(np.float32), 4), best_pix["min_area"])
            overlay = vis.copy()
            overlay[pred_filt > 0] = overlay[pred_filt > 0] * 0.4 + np.array([0.0, 1.0, 0.0]) * 0.6
            out_png = smoke_dir / f"smoke_{i}_{fname}"
            Image.fromarray((overlay * 255).astype(np.uint8)).save(out_png)
            print(f"  Saved smoke image -> {out_png}")

    # Save config.json
    cfg_out = {
        "anomalib_version": anomalib.__version__,
        "torch_version": torch.__version__,
        "seed": seed,
        "protocol": "Protocol B custom split",
        "manifest_hashes": {
            "train_sha256": train_hash,
            "val_sha256": val_hash,
            "test_sha256": test_hash,
        },
        "settings": {
            "backbone": backbone,
            "layers": list(layers),
            "coreset_sampling_ratio": coreset_ratio,
            "num_neighbors": num_neighbors,
            "image_size": [256, 256],
            "center_crop": None,
            "batch_size": batch_size,
            "border_margin_px": 4,
        },
        "memory_bank_shape": list(model.memory_bank.shape),
        "fit_time_s": round(fit_time_s, 2),
        "peak_vram_mib": round(peak_vram_mib, 1),
        "score_calibration_note": "PatchCore anomaly scores are uncalibrated nearest-neighbor Euclidean distances, NOT calibrated probabilities.",
        "validation_metrics": {
            "image_level": {
                "auroc": img_auroc,
                "chosen_threshold": best_img_res["thr"],
                "precision": best_img_res["precision"],
                "recall": best_img_res["recall"],
                "f1": best_img_res["f1"],
                "misses_fn": best_img_res["fn"],
                "false_alarms_fp": best_img_res["fp"],
            },
            "pixel_level": {
                "chosen_threshold": best_pix["thr"],
                "min_component_area": best_pix["min_area"],
                "dice_defective": best_pix["dice"],
                "iou_defective": best_pix["iou"],
                "fp_rate_normal": best_pix["fp_rate"],
                "empty_preds": best_pix["empty_preds"],
                "per_defect_type": per_defect,
            },
        },
    }
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg_out, f, indent=2)
    print(f"\nSaved config -> {out_dir / 'config.json'}")


if __name__ == "__main__":
    main()
