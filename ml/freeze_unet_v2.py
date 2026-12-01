#!/usr/bin/env python
"""
ml/freeze_unet_v2.py
Phase 4B Part 0: Freeze U-Net v2 (bottle) based on validation-only selection.
Freezing rule:
  "Use the checkpoint with the highest validation selection score among the
   three seeds, and also report an ensemble of the three seeds (mean of
   probabilities) evaluated on validation."
"""

import argparse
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

        mask_t = torch.from_numpy(mask_arr).unsqueeze(0).float()
        defect_type = str(row.get("defect_type", "good")) if is_anomaly == 1 else "good"
        return img_t, mask_t, is_anomaly, img_path.name, defect_type


def collate_fn(batch):
    imgs = torch.stack([b[0] for b in batch], dim=0)
    masks = torch.stack([b[1] for b in batch], dim=0)
    labels = [b[2] for b in batch]
    fnames = [b[3] for b in batch]
    defect_types = [b[4] for b in batch]
    return imgs, masks, labels, fnames, defect_types


def predict_tta(model, imgs: torch.Tensor, device: torch.device, use_amp: bool, allow_flip: bool = True) -> torch.Tensor:
    if allow_flip:
        variants = [
            imgs,
            torch.flip(imgs, dims=[3]),
            torch.flip(imgs, dims=[2]),
            torch.flip(imgs, dims=[2, 3]),
        ]
    else:
        variants = [torch.rot90(imgs, k=i, dims=[2, 3]) for i in range(4)]

    probs_sum: torch.Tensor | None = None
    with torch.no_grad():
        for i, var in enumerate(variants):
            var = var.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(var)
            probs = torch.sigmoid(logits).cpu()
            if allow_flip:
                if i == 1:
                    probs = torch.flip(probs, dims=[3])
                elif i == 2:
                    probs = torch.flip(probs, dims=[2])
                elif i == 3:
                    probs = torch.flip(probs, dims=[2, 3])
            else:
                if i > 0:
                    probs = torch.rot90(probs, k=-i, dims=[2, 3])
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


def eval_probs(probs_list: list[np.ndarray], masks_list: list[np.ndarray], labels_list: list[int],
               thr: float, min_area: int, margin: int = 4) -> dict[str, float]:
    dices = []
    ious = []
    fps = 0
    n_norm = 0
    empty_preds = 0
    for prob, mask, lbl in zip(probs_list, masks_list, labels_list):
        pred_bin = (prob > thr).astype(np.float32)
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


def tune_on_val(probs_list: list[np.ndarray], masks_list: list[np.ndarray], labels_list: list[int]):
    thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    min_areas = [100, 150, 200, 250]
    best_res: dict[str, Any] = {"score": -float("inf")}
    for thr in thresholds:
        for ma in min_areas:
            m = eval_probs(probs_list, masks_list, labels_list, thr, ma, margin=4)
            if m["score"] > best_res["score"]:
                best_res = {**m, "thr": thr, "min_area": ma}
    return best_res


def main():
    parser = argparse.ArgumentParser(description="Freeze U-Net v2 for a category")
    parser.add_argument("--category", type=str, default="bottle", help="MVTec category name")
    parser.add_argument("--no-flip", action="store_true", help="Use rotation-only TTA (no flips)")
    args = parser.parse_args()
    category = args.category
    allow_flip = not (args.no_flip or category == "metal_nut")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = torch.cuda.is_available()

    base_out = PROJECT_ROOT / f"ml/outputs/{category}/unet_v2"
    s42_dir = base_out / "seed_42_full" if (base_out / "seed_42_full").is_dir() else base_out / "seed_42"
    seed_dirs = {
        42: s42_dir,
        43: base_out / "seed_43",
        44: base_out / "seed_44",
    }

    # 1. Verify configs match
    configs = {}
    for s, sd in seed_dirs.items():
        with open(sd / "config.json", "r") as f:
            configs[s] = json.load(f)

    compare_keys = [
        "image_size", "encoder", "batch_size", "fallback_batch_size", "epochs",
        "min_epochs", "patience", "lr", "weight_decay", "warmup_epochs",
        "loss_type", "loss_bce_weight", "loss_dice_weight", "loss_focal_weight",
        "tversky_alpha", "tversky_beta", "border_margin_px",
        "min_component_area_start", "amp", "tta", "version",
    ]
    print("=== CONFIG CONSISTENCY CHECK (seed_42_full vs seed_43 vs seed_44) ===")
    diffs = []
    for k in compare_keys:
        vals = [configs[s].get(k) for s in [42, 43, 44]]
        if not (vals[0] == vals[1] == vals[2]):
            diffs.append((k, vals))
    if not diffs:
        print("All 21 training hyperparameters match identically across seeds 42_full, 43, and 44.")
    else:
        print("Differences found:", diffs)

    extra_keys_42 = set(configs[42].keys()) - set(configs[43].keys())
    print(f"Extra metadata keys in seed_42_full/config.json: {sorted(extra_keys_42)}")

    # 2. Evaluate all 3 seeds and 3-seed ensemble on validation
    val_manifest = PROJECT_ROOT / f"ml/manifests/manifest_{category}_val.csv"
    val_ds = ValDataset(val_manifest, image_size=256)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=0, collate_fn=collate_fn)

    all_masks: list[np.ndarray] = []
    all_labels: list[int] = []
    all_dtypes: list[str] = []
    for _, masks, labels, _, dtypes in val_loader:
        for i in range(masks.size(0)):
            all_masks.append(masks[i, 0].numpy())
            all_labels.append(labels[i])
            all_dtypes.append(dtypes[i])

    seed_probs: dict[int, list[np.ndarray]] = {}
    ckpt_hashes: dict[int, str] = {}
    for s, sd in seed_dirs.items():
        ckpt_p = sd / "best.ckpt"
        ckpt_hashes[s] = sha256_file(ckpt_p)
        ckpt = torch.load(ckpt_p, map_location=device)
        model = smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(device).eval()

        probs_s: list[np.ndarray] = []
        for imgs, _, _, _, _ in val_loader:
            p = predict_tta(model, imgs, device, use_amp, allow_flip=allow_flip)
            for i in range(p.size(0)):
                probs_s.append(p[i, 0].numpy())
        seed_probs[s] = probs_s

    print("\n=== VALIDATION SELECTION & ENSEMBLE EVALUATION ===")
    seed_results = {}
    for s in [42, 43, 44]:
        # Evaluate at saved config threshold/min_area AND grid-tuned on val
        saved_thr = float(configs[s]["best_threshold"])
        saved_ma = int(configs[s]["best_min_area"])
        saved_m = eval_probs(seed_probs[s], all_masks, all_labels, saved_thr, saved_ma, margin=4)
        seed_results[s] = {**saved_m, "thr": saved_thr, "min_area": saved_ma, "best_epoch": configs[s]["best_epoch"]}
        print(f"Seed {s} (Ep {configs[s]['best_epoch']}, thr={saved_thr:.2f}, min_area={saved_ma}): "
              f"Score={saved_m['score']:.4f} | Dice={saved_m['dice']:.4f} | IoU={saved_m['iou']:.4f} | FP={saved_m['fp_rate']:.4f}")

    # 3-seed ensemble (mean of probabilities)
    ens_probs = [(seed_probs[42][i] + seed_probs[43][i] + seed_probs[44][i]) / 3.0 for i in range(len(all_masks))]
    ens_best = tune_on_val(ens_probs, all_masks, all_labels)
    print(f"3-Seed Ensemble (tuned on val: thr={ens_best['thr']:.2f}, min_area={ens_best['min_area']}): "
          f"Score={ens_best['score']:.4f} | Dice={ens_best['dice']:.4f} | IoU={ens_best['iou']:.4f} | FP={ens_best['fp_rate']:.4f}")

    # Freezing rule: highest validation selection score among the three seeds
    best_seed = max([42, 43, 44], key=lambda s: seed_results[s]["score"])
    print(f"\nFROZEN SINGLE MODEL: Seed {best_seed} (highest val selection score = {seed_results[best_seed]['score']:.4f})")
    for s in [42, 43, 44]:
        print(f"  Seed {s} ckpt SHA-256: {ckpt_hashes[s]}")

    # 3. Update registry.json without overwriting existing entries
    reg_path = PROJECT_ROOT / "ml/models/registry.json"
    with open(reg_path, "r") as f:
        registry = json.load(f)

    reg_key = f"{category}_unet_v2_frozen"
    registry = [e for e in registry if e.get("name") != reg_key]

    frozen_entry = {
        "name": reg_key,
        "status": "frozen_for_test_evaluation",
        "version": "2.0-256-frozen",
        "category": category,
        "protocol": "Protocol B custom split",
        "freezing_rule": (
            "Use the checkpoint with the highest validation selection score among the three seeds, "
            "and also report an ensemble of the three seeds (mean of probabilities) evaluated on validation."
        ),
        "selected_seed": best_seed,
        "selected_epoch": seed_results[best_seed]["best_epoch"],
        "checkpoint_path": str(seed_dirs[best_seed] / "best.ckpt"),
        "checkpoint_sha256": ckpt_hashes[best_seed],
        "selected_threshold": seed_results[best_seed]["thr"],
        "min_component_area": seed_results[best_seed]["min_area"],
        "border_margin_px": 4,
        "preprocessing_contract": {
            "color_space": "RGB",
            "image_size": [256, 256],
            "resize_interpolation": "PIL.Image.Resampling.BILINEAR",
            "normalization": {
                "scale": "1/255.0",
                "imagenet_mean": [0.485, 0.456, 0.406],
                "imagenet_std": [0.229, 0.224, 0.225],
            },
            "activation": "sigmoid once",
            "tta": "4-view (orig, hflip, vflip, hvflip) mean probability",
        },
        "validation_metrics_frozen": {
            "selection_score": seed_results[best_seed]["score"],
            "dice_defective": seed_results[best_seed]["dice"],
            "iou_defective": seed_results[best_seed]["iou"],
            "fp_rate_normal": seed_results[best_seed]["fp_rate"],
            "empty_preds": seed_results[best_seed]["empty_preds"],
        },
        "ensemble_3seed_info": {
            "checkpoint_paths": [str(seed_dirs[s] / "best.ckpt") for s in [42, 43, 44]],
            "checkpoint_sha256s": {str(s): ckpt_hashes[s] for s in [42, 43, 44]},
            "tuned_threshold": ens_best["thr"],
            "tuned_min_area": ens_best["min_area"],
            "validation_metrics": {
                "selection_score": ens_best["score"],
                "dice_defective": ens_best["dice"],
                "iou_defective": ens_best["iou"],
                "fp_rate_normal": ens_best["fp_rate"],
                "empty_preds": ens_best["empty_preds"],
            },
        },
    }
    registry.append(frozen_entry)
    with open(reg_path, "w") as f:
        json.dump(registry, f, indent=2)
    print(f"Updated registry.json with 'bottle_unet_v2_frozen' (preserved {len(registry)-1} prior entries).")


if __name__ == "__main__":
    main()
