# Phase 4C — Held-Out Test Evaluation Protocol (`bottle`, Protocol B)

**Status:** LOCKED BEFORE TEST EVALUATION  
**Category:** `bottle`  
**Split:** `ml/manifests/manifest_bottle_test.csv` (32 images: 20 normal `good`, 12 defective: 4 `broken_large`, 4 `broken_small`, 4 `contamination`)

---

## 1. Frozen Models & Preprocessing Contracts

### A. Frozen U-Net v2 (`bottle_unet_v2_frozen`)
- **Checkpoint:** `ml/outputs/bottle/unet_v2/seed_42_full/best.ckpt`
- **SHA-256:** `527540ccdb813e6959a9453f24828dbb767ad028c92af53da4ca80a5a9fec9a2`
- **Architecture:** U-Net (`resnet34` encoder, ImageNet-pretrained)
- **Preprocessing Contract:**
  - Color space: `RGB`
  - Resize: `256 x 256` via `PIL.Image.Resampling.BILINEAR`
  - Scale: `/ 255.0`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
  - Inference: 4-view TTA (`orig`, `hflip`, `vflip`, `hvflip`) mean probability after `sigmoid` once
- **Post-Processing:**
  - Pixel threshold: `0.40`
  - Border margin ignored: `4 px` on all four sides
  - Minimum connected-component area: `100 px` (8-connectivity)

### B. Frozen PatchCore (`bottle_patchcore_frozen`)
- **Checkpoint:** `ml/outputs/bottle/patchcore/patchcore_model.ckpt`
- **Architecture:** `PatchcoreModel` (`wide_resnet50_2`, `layers=("layer2", "layer3")`, `coreset_sampling_ratio=0.1`, `num_neighbors=9`)
- **Preprocessing Contract:**
  - Color space: `RGB`
  - Resize: `256 x 256` via `torchvision.transforms.v2.Resize((256, 256), antialias=True)` with **no center crop**
  - Scale: `/ 255.0`, ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`)
- **Post-Processing:**
  - Image-level anomaly score threshold: `41.9223` (uncalibrated nearest-neighbor Euclidean distance)
  - Pixel-level anomaly map threshold: `38.4844`
  - Border margin ignored: `4 px` on all four sides
  - Minimum connected-component area: `100 px` (8-connectivity)

---

## 2. Image-Level Decision Rules to Compare
- **Rule A (PatchCore only):** Image flagged positive if `patchcore_score >= 41.9223`.
- **Rule B (U-Net only):** Image flagged positive if U-Net produces at least one connected component `>= 100 px` at `prob > 0.40` outside the `4 px` border margin.
- **Rule C (Either flags — OR):** Positive if `Rule A OR Rule B`.
- **Rule D (Both flag — AND):** Positive if `Rule A AND Rule B`.

---

## 3. Metrics Reported
- **Image-Level (Rules A, B, C, D):** Confusion matrix (`TP`, `FP`, `TN`, `FN`), Precision, Recall, F1, False-Alarm Rate (`FP / 20`), 95% Wilson confidence intervals for proportions, and AUROC with 95% bootstrap confidence intervals (10,000 resamples) for PatchCore raw score and U-Net interior max probability.
- **Pixel-Level (12 defective test images, U-Net & PatchCore):** Per-image Dice and IoU, overall mean +/- std, per-defect-type mean (`broken_large`, `broken_small`, `contamination`), empty prediction count, and predicted vs. true mask area error (absolute pixel error and `pred / true` ratio).
- **System Metrics:** Mean inference time per image (ms) after GPU warm-up for U-Net (with 4-view TTA), PatchCore, and combined pipeline; peak GPU VRAM (MiB).
- **Error Analysis:** Visual gallery and plain-language explanation for any test image misclassified at image-level or scoring `Dice < 0.70`.

---

## 4. Non-Modification Guarantee
**No threshold, connected-component filter, border margin, checkpoint, or model code path may be modified after observing test-set results.** If a bug is discovered in the evaluation harness itself, only the evaluation bug will be disclosed, fixed, and re-run without altering any model or threshold.
