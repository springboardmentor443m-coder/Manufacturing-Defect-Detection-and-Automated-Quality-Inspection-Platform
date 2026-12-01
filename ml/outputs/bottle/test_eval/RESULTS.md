# Phase 4C — Held-Out Test Evaluation Results (`bottle`, Protocol B)

**Evaluation Date:** 2026-11-25  
**Split Evaluated:** `ml/manifests/manifest_bottle_test.csv` (32 images: 20 `good`, 12 defective: 4 `broken_large`, 4 `broken_small`, 4 `contamination`)  
**Frozen Models:**
- **U-Net v2 Frozen (`bottle_unet_v2_frozen`):** `ml/outputs/bottle/unet_v2/seed_42_full/best.ckpt` (`SHA-256: 527540ccdb813e6959a9453f24828dbb767ad028c92af53da4ca80a5a9fec9a2`), `thr=0.40`, `min_area=100`, `margin=4`, 4-view TTA.
- **PatchCore Frozen (`bottle_patchcore_frozen`):** `ml/outputs/bottle/patchcore/patchcore_model.ckpt` (`SHA-256: 8093d4c05babe77aebc423cb9b57f301844fdc29caae31edbac936d42e9be9b8`), `img_thr=41.9223`, `pix_thr=38.4844`, `min_area=100`, `margin=4`.

---

## 1. Protocol & Integrity Verification
- **Locked Protocol:** [`ml/outputs/bottle/test_eval/PROTOCOL.md`](PROTOCOL.md) (written prior to running test inference; no thresholds, filters, checkpoints, or code paths were modified after observing test results).
- **Manifest Hashes:** All three manifests (`train`: 217, `val`: 43, `test`: 32) matched their recorded SHA-256 hashes in `ml/models/registry.json`, with **0 overlap** between `test` and `train`/`val`.

---

## 2. Image-Level Test Results ($N = 32$: 20 Normal, 12 Defective)

- **PatchCore Raw Score AUROC:** **`1.0000`** (95% Bootstrap CI: `[1.0000, 1.0000]`)
- **U-Net Interior Max Probability AUROC:** **`1.0000`** (95% Bootstrap CI: `[1.0000, 1.0000]`)

| Decision Rule | TP | FP | TN | FN | Precision (95% Wilson CI) | Recall (95% Wilson CI) | F1 | False-Alarm Rate (95% Wilson CI) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Rule A (PatchCore only)** | 12 | 0 | 20 | 0 | `1.0000` (`[0.758, 1.000]`) | `1.0000` (`[0.758, 1.000]`) | `1.0000` | `0.0000` (`[0.000, 0.161]`) |
| **Rule B (U-Net only)** | 12 | 1 | 19 | 0 | `0.9231` (`[0.667, 0.986]`) | `1.0000` (`[0.758, 1.000]`) | `0.9600` | `0.0500` (`[0.009, 0.236]`) |
| **Rule C (Either OR)** | 12 | 1 | 19 | 0 | `0.9231` (`[0.667, 0.986]`) | `1.0000` (`[0.758, 1.000]`) | `0.9600` | `0.0500` (`[0.009, 0.236]`) |
| **Rule D (Both AND)** | 12 | 0 | 20 | 0 | `1.0000` (`[0.758, 1.000]`) | `1.0000` (`[0.758, 1.000]`) | `1.0000` | `0.0000` (`[0.000, 0.161]`) |

> **Confidence Interval Width Note:** Because the held-out test set has only **12 defective** and **20 normal** images, the 95% Wilson CIs are **very wide** (e.g., `1.0000` recall has a lower bound of `0.758`, and `0.0000` false-alarm rate has an upper bound of `0.161`—meaning up to ~16% false alarms or ~24% misses remain statistically plausible).

---

## 3. Pixel-Level Test Results (12 Defective Test Images)

| Defect Type | File | True Area | U-Net Pred Area | U-Net Ratio | U-Net Abs Err | U-Net Dice | U-Net IoU | PC Pred Area | PC Ratio | PC Abs Err | PC Dice | PC IoU |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `broken_large` | `014.png` | 3094 | 3139 | 1.0145 | 45 | 0.9212 | 0.8540 | 3430 | 1.1086 | 336 | 0.7477 | 0.5971 |
| `broken_large` | `004.png` | 2678 | 2942 | 1.0986 | 264 | 0.8982 | 0.8152 | 4372 | 1.6326 | 1694 | 0.7067 | 0.5464 |
| `broken_large` | `009.png` | 5743 | 5610 | 0.9768 | 133 | 0.9347 | 0.8775 | 5935 | 1.0334 | 192 | 0.7984 | 0.6645 |
| `broken_large` | `001.png` | 6192 | 8559 | 1.3823 | 2367 | 0.8333 | 0.7142 | 10542 | 1.7025 | 4350 | 0.7291 | 0.5736 |
| `broken_small` | `003.png` | 5284 | 5665 | 1.0721 | 381 | 0.9301 | 0.8694 | 5706 | 1.0799 | 422 | 0.8122 | 0.6838 |
| `broken_small` | `017.png` | 1650 | 1603 | 0.9715 | 47 | 0.8982 | 0.8153 | 2708 | 1.6412 | 1058 | 0.7109 | 0.5514 |
| `broken_small` | `016.png` | 1338 | 1448 | 1.0822 | 110 | 0.9533 | 0.9108 | 2072 | 1.5486 | 734 | 0.7601 | 0.6131 |
| `broken_small` | `013.png` | 2119 | 1392 | 0.6569 | 727 | 0.7531 | 0.6039 | 2735 | 1.2907 | 616 | 0.7062 | 0.5459 |
| `contamination`| `020.png` | 9821 | 9775 | 0.9953 | 46 | 0.9919 | 0.9840 | 1167 | 0.1188 | 8654 | 0.2124 | 0.1188 |
| `contamination`| `015.png` | 2727 | 3739 | 1.3711 | 1012 | 0.8302 | 0.7097 | 4322 | 1.5849 | 1595 | 0.5530 | 0.3822 |
| `contamination`| `013.png` | 3230 | 3215 | 0.9954 | 15 | 0.9651 | 0.9325 | 8996 | 2.7851 | 5766 | 0.5284 | 0.3590 |
| `contamination`| `008.png` | 10818 | 7087 | 0.6551 | 3731 | 0.7798 | 0.6391 | 5948 | 0.5498 | 4870 | 0.6853 | 0.5213 |

### Summary by Defect Type & Overall
- **U-Net Overall:** Dice = **`0.8908 +/- 0.0721`**, IoU = **`0.8105 +/- 0.1142`**, Empty Predictions = **`0 / 12`**
  - `broken_large` ($n=4$): Dice = `0.8968`, IoU = `0.8152`
  - `broken_small` ($n=4$): Dice = `0.8837`, IoU = `0.7998`
  - `contamination` ($n=4$): Dice = `0.8918`, IoU = `0.8163`
- **PatchCore Overall:** Dice = **`0.6625 +/- 0.1585`**, IoU = **`0.5131 +/- 0.1508`**, Empty Predictions = **`0 / 12`**
  - `broken_large` ($n=4$): Dice = `0.7455`, IoU = `0.5954`
  - `broken_small` ($n=4$): Dice = `0.7473`, IoU = `0.5985`
  - `contamination` ($n=4$): Dice = `0.4948`, IoU = `0.3453`

---

## 4. System Metrics (Post Warm-Up, $N = 32$)
- **U-Net v2 (4-view TTA):** `37.81 ms/img` (std = `5.84 ms`)
- **PatchCore:** `32.85 ms/img` (std = `1.42 ms`)
- **Full Combined Pipeline:** `70.72 ms/img` (std = `6.52 ms`)
- **Peak GPU VRAM:** `721.2 MiB`

---

## 5. Validation vs. Test Generalization Comparison

| Model | Metric | Validation ($N=43$) | Held-Out Test ($N=32$) | Gap (Test - Val) |
| :--- | :--- | :---: | :---: | :---: |
| **U-Net v2 Frozen** | Image AUROC | `1.0000` | `1.0000` | `0.0000` |
| **U-Net v2 Frozen** | Image F1 (Rule B) | `1.0000` | `0.9600` | `-0.0400` (1 FP on `good/006.png`) |
| **U-Net v2 Frozen** | Normal False-Alarm Rate | `0.0000` | `0.0500` | `+0.0500` |
| **U-Net v2 Frozen** | Defective Pixel Dice | `0.9118` | `0.8908` | `-0.0210` |
| **PatchCore Frozen** | Image AUROC | `1.0000` | `1.0000` | `0.0000` |
| **PatchCore Frozen** | Image F1 (Rule A) | `1.0000` | `1.0000` | `0.0000` |
| **PatchCore Frozen** | Normal False-Alarm Rate | `0.0000` | `0.0000` | `0.0000` |
| **PatchCore Frozen** | Defective Pixel Dice | `0.7922` | `0.6625` | `-0.1297` |

**Optimistic Validation Numbers:**
- **PatchCore's pixel-level Dice (`0.7922` val vs `0.6625` test, `-0.1297` drop)** was noticeably optimistic because the pixel threshold (`38.4844`) was tuned on 12 validation defects and did not generalize well to large uniform interior `contamination` defects (`020.png`) or thin/elongated contamination (`015.png`, `013.png`).
- **U-Net's validation `0.0000` normal FP rate** was slightly optimistic (`0.0500` / 1 FP on test). U-Net's pixel Dice generalized strongly (`0.9118` -> `0.8908`).

---

## 6. Error Analysis (`error_gallery.png`)
Saved gallery: [`ml/outputs/bottle/test_eval/error_gallery.png`](error_gallery.png)
1. **`contamination/020.png` (PatchCore Dice = `0.2124`, U-Net Dice = `0.9919`):** Smooth brownish liquid filling the bottle center; PatchCore only activates near the center gradient (`1167 px` vs `9821 px` true), whereas U-Net segments the whole disk.
2. **`contamination/015.png` (PatchCore Dice = `0.5530`, U-Net Dice = `0.8302`):** Thin curved defect inside the bottle; PatchCore's coarse feature map + Gaussian smoothing smears it into a broad blob (`4322 px` vs `2727 px`).
3. **`contamination/013.png` (PatchCore Dice = `0.5284`, U-Net Dice = `0.9651`):** Foreign object from the left rim; PatchCore creates a wide halo (`8996 px` vs `3230 px`, `2.79x` area), while U-Net tracks the exact object edges.
4. **`contamination/008.png` (PatchCore Dice = `0.6853`, U-Net Dice = `0.7798`):** Large liquid/bubble region (`10818 px`); PatchCore misses the smoother lower-left edge (`5948 px`).
5. **`good/006.png` (U-Net FP: `Rule B = 1`, `maxP = 0.710`; PatchCore TN: `Rule A = 0`, `score = 26.38`):** Normal bottle with a faint reflection/lighting spot in the lower interior that triggered U-Net above `0.40` and `100 px`, while PatchCore kept it well below `41.9223`.

---

## 7. Limitations
1. **Small Sample Size:** Only 32 test images (20 normal, 12 defective — 4 per defect type), yielding wide 95% confidence intervals.
2. **Single Category:** Evaluated only on `bottle`; results do not establish performance on other MVTec categories or real factory camera feeds.
3. **Custom Protocol B Split:** Our train/val/test split differs from standard MVTec AD evaluation, so numbers are **not directly comparable** to published MVTec AD benchmarks.
4. **Closed Defect Taxonomy in U-Net:** U-Net v2 was trained only on three known defect types (`broken_large`, `broken_small`, `contamination`). Novel defect types rely on PatchCore (Rule A/C) for detection.
