#!/usr/bin/env python
"""
ml/phase4b_summary.py
Phase 4B Part 3: Add PatchCore to registry.json and print validation-only
comparison table of U-Net v2 (frozen & 3-seed ensemble) vs PatchCore.
"""

import hashlib
import io
import json
import sys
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
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
from PIL import Image
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


class ValDataset(Dataset):
    def __init__(self, manifest_path: Path, image_size: int = 256):
        self.df = pd.read_csv(manifest_path)
        self.image_size = image_size
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        img_path = Path(str(row["image_path"]))
        if not img_path.is_file():
            img_path = PROJECT_ROOT / str(row["image_path"])
        with Image.open(img_path) as img:
            img_rgb = img.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BILINEAR)
            img_arr = np.array(img_rgb, dtype=np.float32) / 255.0
        img_norm = (img_arr - self.mean) / self.std
        img_t = torch.from_numpy(img_norm.transpose(2, 0, 1)).float()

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
        return img_t, mask_arr, is_anomaly, img_path.name, defect_type


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    masks = np.stack([b[1] for b in batch], axis=0)
    labels = [b[2] for b in batch]
    fnames = [b[3] for b in batch]
    dtypes = [b[4] for b in batch]
    return imgs, masks, labels, fnames, dtypes


def predict_tta(model, imgs: torch.Tensor, device: torch.device, use_amp: bool) -> torch.Tensor:
    variants = [imgs, torch.flip(imgs, dims=[3]), torch.flip(imgs, dims=[2]), torch.flip(imgs, dims=[2, 3])]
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
    return probs_sum / 4.0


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


def eval_unet_metrics(probs_list: list[np.ndarray], masks_list: list[np.ndarray], labels_list: list[int],
                      dtypes_list: list[str], thr: float, min_area: int, margin: int = 4) -> dict[str, Any]:
    # Image-level score = max probability inside 4px interior
    img_scores = np.array([float(p[margin:-margin, margin:-margin].max()) for p in probs_list])
    y_true = np.array(labels_list)
    auroc = float(roc_auc_score(y_true, img_scores))

    # Binary image-level decision using pixel mask + CC filter (consistent with FP definition)
    y_pred = []
    dices_by_dt: dict[str, list[float]] = {"broken_large": [], "broken_small": [], "contamination": []}
    all_dices = []
    for prob, mask, lbl, dt in zip(probs_list, masks_list, labels_list, dtypes_list):
        pred_filt = filter_min_area(apply_border_margin((prob > thr).astype(np.float32), margin), min_area)
        y_pred.append(1 if pred_filt.sum() > 0 else 0)
        if lbl == 1:
            true_m = apply_border_margin(mask, margin)
            inter = float((pred_filt * true_m).sum())
            tot = float(pred_filt.sum() + true_m.sum())
            dice = (2.0 * inter / tot) if tot > 0 else 0.0
            all_dices.append(dice)
            dices_by_dt[dt].append(dice)

    y_pred_arr = np.array(y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred_arr, average="binary", zero_division=0)
    return {
        "auroc": auroc,
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "fp": int(((y_pred_arr == 1) & (y_true == 0)).sum()),
        "fn": int(((y_pred_arr == 0) & (y_true == 1)).sum()),
        "dice_overall": float(np.mean(all_dices)),
        "dice_broken_large": float(np.mean(dices_by_dt["broken_large"])),
        "dice_broken_small": float(np.mean(dices_by_dt["broken_small"])),
        "dice_contamination": float(np.mean(dices_by_dt["contamination"])),
    }


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

    val_manifest = PROJECT_ROOT / "ml/manifests/manifest_bottle_val.csv"
    val_ds = ValDataset(val_manifest, image_size=256)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_fn)

    all_masks, all_labels, all_dtypes = [], [], []
    for _, masks, labels, _, dtypes in val_loader:
        for i in range(len(labels)):
            all_masks.append(masks[i])
            all_labels.append(labels[i])
            all_dtypes.append(dtypes[i])

    seed_dirs = {
        42: PROJECT_ROOT / "ml/outputs/bottle/unet_v2/seed_42_full",
        43: PROJECT_ROOT / "ml/outputs/bottle/unet_v2/seed_43",
        44: PROJECT_ROOT / "ml/outputs/bottle/unet_v2/seed_44",
    }
    seed_probs: dict[int, list[np.ndarray]] = {}
    for s, sd in seed_dirs.items():
        ckpt = torch.load(sd / "best.ckpt", map_location=device)
        m = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        m.load_state_dict(ckpt["model_state_dict"])
        m.to(device).eval()
        ps = []
        for imgs, _, _, _, _ in val_loader:
            p = predict_tta(m, imgs, device, use_amp)
            for i in range(p.size(0)):
                ps.append(p[i, 0].numpy())
        seed_probs[s] = ps

    ens_probs = [(seed_probs[42][i] + seed_probs[43][i] + seed_probs[44][i]) / 3.0 for i in range(len(all_masks))]

    unet_frozen_m = eval_unet_metrics(seed_probs[42], all_masks, all_labels, all_dtypes, thr=0.40, min_area=100)
    unet_ens_m = eval_unet_metrics(ens_probs, all_masks, all_labels, all_dtypes, thr=0.40, min_area=100)

    # Load PatchCore config + val_scores.csv
    pc_dir = PROJECT_ROOT / "ml/outputs/bottle/patchcore"
    with open(pc_dir / "config.json", "r") as f:
        pc_cfg = json.load(f)
    val_scores_df = pd.read_csv(pc_dir / "val_scores.csv")
    norm_scores = val_scores_df[val_scores_df["is_anomaly"] == 0]["anomaly_score"]
    def_scores = val_scores_df[val_scores_df["is_anomaly"] == 1]["anomaly_score"]
    print(f"PatchCore Normal Score Range   : min={norm_scores.min():.4f}, max={norm_scores.max():.4f}")
    print(f"PatchCore Defective Score Range: min={def_scores.min():.4f}, max={def_scores.max():.4f}")
    print("PatchCore Top 3 Highest-Scoring Normal Images:")
    top3_norm = val_scores_df[val_scores_df["is_anomaly"] == 0].sort_values("anomaly_score", ascending=False).head(3)
    for _, r in top3_norm.iterrows():
        print(f"  - {r['filename']}: score={r['anomaly_score']:.4f}, amap_max={r['amap_max']:.4f}")

    pc_img = pc_cfg["validation_metrics"]["image_level"]
    pc_pix = pc_cfg["validation_metrics"]["pixel_level"]
    pc_dt = pc_pix["per_defect_type"]

    # Update registry.json with bottle_patchcore
    reg_path = PROJECT_ROOT / "ml/models/registry.json"
    with open(reg_path, "r") as f:
        registry = json.load(f)

    registry = [e for e in registry if e.get("name") != "bottle_patchcore"]
    pc_ckpt = pc_dir / "patchcore_model.ckpt"
    pc_entry = {
        "name": "bottle_patchcore",
        "version": "1.0-anomalib-2.7.1",
        "category": "bottle",
        "protocol": "Protocol B custom split",
        "manifest_hashes": pc_cfg["manifest_hashes"],
        "settings": pc_cfg["settings"],
        "thresholds": {
            "image_level_score_threshold": pc_img["chosen_threshold"],
            "pixel_level_map_threshold": pc_pix["chosen_threshold"],
            "min_component_area": pc_pix["min_component_area"],
            "border_margin_px": 4,
            "note": pc_cfg["score_calibration_note"],
        },
        "validation_metrics": pc_cfg["validation_metrics"],
        "artifacts": {
            "checkpoint": str(pc_ckpt),
            "checkpoint_sha256": sha256_file(pc_ckpt),
            "config": str(pc_dir / "config.json"),
            "val_scores": str(pc_dir / "val_scores.csv"),
            "val_anomaly_maps": str(pc_dir / "val_anomaly_maps.npz"),
            "defective_gallery": str(pc_dir / "gallery/defective_gallery.png"),
            "normal_top3_gallery": str(pc_dir / "gallery/normal_top3_gallery.png"),
        },
    }
    registry.append(pc_entry)
    with open(reg_path, "w") as f:
        json.dump(registry, f, indent=2)
    print(f"\nUpdated registry.json with 'bottle_patchcore' (total entries: {len(registry)}).")

    # Comparison Table
    rows = [
        {
            "Model": "U-Net v2 Frozen (Seed 42)",
            "Img_AUROC": round(unet_frozen_m["auroc"], 4),
            "Img_Prec": round(unet_frozen_m["precision"], 4),
            "Img_Rec": round(unet_frozen_m["recall"], 4),
            "Img_F1": round(unet_frozen_m["f1"], 4),
            "Misses_FN": unet_frozen_m["fn"],
            "FalseAlarms_FP": unet_frozen_m["fp"],
            "Pixel_Dice_All": round(unet_frozen_m["dice_overall"], 4),
            "Dice_broken_large": round(unet_frozen_m["dice_broken_large"], 4),
            "Dice_broken_small": round(unet_frozen_m["dice_broken_small"], 4),
            "Dice_contamination": round(unet_frozen_m["dice_contamination"], 4),
        },
        {
            "Model": "U-Net v2 3-Seed Ensemble",
            "Img_AUROC": round(unet_ens_m["auroc"], 4),
            "Img_Prec": round(unet_ens_m["precision"], 4),
            "Img_Rec": round(unet_ens_m["recall"], 4),
            "Img_F1": round(unet_ens_m["f1"], 4),
            "Misses_FN": unet_ens_m["fn"],
            "FalseAlarms_FP": unet_ens_m["fp"],
            "Pixel_Dice_All": round(unet_ens_m["dice_overall"], 4),
            "Dice_broken_large": round(unet_ens_m["dice_broken_large"], 4),
            "Dice_broken_small": round(unet_ens_m["dice_broken_small"], 4),
            "Dice_contamination": round(unet_ens_m["dice_contamination"], 4),
        },
        {
            "Model": "PatchCore (wide_resnet50_2)",
            "Img_AUROC": round(pc_img["auroc"], 4),
            "Img_Prec": round(pc_img["precision"], 4),
            "Img_Rec": round(pc_img["recall"], 4),
            "Img_F1": round(pc_img["f1"], 4),
            "Misses_FN": pc_img["misses_fn"],
            "FalseAlarms_FP": pc_img["false_alarms_fp"],
            "Pixel_Dice_All": round(pc_pix["dice_defective"], 4),
            "Dice_broken_large": round(pc_dt["broken_large"]["mean_dice"], 4),
            "Dice_broken_small": round(pc_dt["broken_small"]["mean_dice"], 4),
            "Dice_contamination": round(pc_dt["contamination"]["mean_dice"], 4),
        },
    ]
    comp_df = pd.DataFrame(rows)
    comp_csv = pc_dir / "unet_vs_patchcore_val.csv"
    comp_df.to_csv(comp_csv, index=False)
    print(f"\n=== VALIDATION COMPARISON: U-NET V2 vs PATCHCORE (saved -> {comp_csv}) ===")
    print(comp_df.to_string(index=False))


if __name__ == "__main__":
    main()
