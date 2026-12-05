# VisionInspect AI — Model Training, Calibration & Protocol B Comparative Evaluation Report

**Project:** VisionInspect AI — Manufacturing Defect Detection & Automated Quality Inspection Platform  
**Dataset:** MVTec AD (`bottle`, `metal_nut`, `tile`)  
**Evaluation Protocol:** Protocol B (Stratified Train / Validation / Held-Out Test Split)  
**Branch:** `shrikrishna-chavan`  
**Audit Basis:** Phases 4D.8, 4D.9, 4E.1, 4E.2A, 4E.2B, and 4E.2C Verified Artifacts  

> [!NOTE]
> **Disclosure & Scope:** All benchmark metrics in this report reflect controlled evaluation on **149 held-out Protocol B test samples** and must **not** be interpreted as standalone production-readiness certification. Training, validation, calibration, and held-out test metrics are strictly separated below, and Protocol A metrics are omitted to preserve cross-model comparability under Protocol B.

---

## 1. Project Overview

VisionInspect AI evaluates two complementary computer vision paradigms for automated visual quality inspection on three approved MVTec AD product categories (`bottle`, `metal_nut`, `tile`):

1. **PatchCore (Unsupervised One-Class Anomaly Detection):** Builds nominal-only patch memory banks without defective training samples or pixel masks, then scores query patches by nearest-neighbor Euclidean distance.
2. **ResNet18 U-Net (Supervised Pixel-Level Defect Segmentation):** Trains a supervised encoder-decoder neural network on labeled normal and defective images with paired pixel-level ground-truth masks.

**Strict Category Isolation:** Each category (`bottle`, `metal_nut`, `tile`) maintains its own **completely independent** PatchCore model, memory bank, calibrated anomaly threshold, U-Net checkpoint, and calibrated segmentation probability threshold. Cross-category weight sharing or threshold sharing is strictly prohibited.

---

## 2. U-Net Training Configuration *(Training Pipeline Design)*

| Configuration Item | Specification |
|---|---|
| **Architecture** | Category-specific `ResNet18UNet` (ImageNet-pretrained ResNet18 encoder + bilinear U-Net decoder, 1-channel raw logit head; decoder channels `[256, 128, 64, 64, 32]`) |
| **Input Resolution** | `256x256` RGB (`ImagePreprocessor`, bilinear resize, ImageNet mean/std normalization) |
| **Mask Resolution** | `256x256` strictly binary `{0.0, 1.0}` (`MaskProcessor`, nearest-neighbor resize; all-zero mask for normal images) |
| **Loss Function** | Composite `BCEWithDiceLoss` (`bce_weight=0.5`, `dice_weight=0.5`, `dice_smooth=1.0`) |
| **Optimizer & Schedule** | `AdamW` (`encoder_lr=1e-4`, `decoder_lr=3e-4`, `weight_decay=1e-4`), cosine annealing (`min_lr=1e-6`), gradient clipping (`1.0`), `batch_size=8`, `seed=42` |
| **Training Environment** | Google Colab GPU (`NVIDIA Tesla T4`, `CUDA 13.0`, `PyTorch 2.14.1+cu130`, `Python 3.13.16`, `float32`) |
| **Category-Specific Training** | Separate Colab runs using category-isolated Protocol B training and validation splits (`freeze_encoder=False`, `max_epochs=40`, `early_stopping_patience=10`) |
| **Checkpoint Selection** | Validation-only selection maximizing validation `micro_dice` while rejecting all-background collapse |
| **Threshold Calibration** | Post-training validation-only probability sweep (`0.10` to `0.90`, step `0.05`) stored in `validation_metrics.json` & `threshold_sweep.json` (never selected on test data) |

---

## 3. U-Net Training & Validation Results *(Training & Validation Splits Only)*

The following metrics come strictly from **Protocol B validation split** evaluation (`43` bottle, `49` metal_nut, `52` tile validation images):

| Metric | Bottle | Metal Nut | Tile |
|---|---:|---:|---:|
| Best Epoch | 19/29 | 31/40 | 39/40 |
| Best Training Selection Micro Dice | 0.8957 | 0.9596 | 0.9096 |
| Validation Threshold | 0.60 | 0.55 | 0.75 |
| Validation Micro Dice | 0.8967 | 0.9596 | 0.9108 |
| Validation Micro IoU | 0.8128 | 0.9224 | 0.8363 |
| Validation Precision | 0.8814 | 0.9680 | 0.9080 |
| Validation Recall | 0.9127 | 0.9514 | 0.9138 |
| Defect-only Mean Dice | 0.8190 | 0.8543 | 0.8810 |
| Defect-only Mean IoU | 0.7201 | 0.7707 | 0.7980 |
| Normal FP Area | 0.0039% | 0.0000% | 0.1097% |
| Pixel AUROC | 0.9715 | 0.9767 | 0.9752 |
| Pixel AP | 0.9328 | 0.9627 | 0.9461 |

### U-Net Checkpoint Artifacts & Verified SHA-256 Checksums
- **Bottle** (`artifacts/models/unet/bottle/unet_bottle.pt`): `a88e685f99264ff32145d30191034675ea09d60aa7775a966c35172932845ff7`
- **Metal Nut** (`artifacts/models/unet/metal_nut/unet_metal_nut.pt`): `13fe2029e39a07e11fa098c070b9dba448d91c4d3aa8c165a7c3a9a13e89c551`
- **Tile** (`artifacts/models/unet/tile/unet_tile.pt`): `fa223a33286d2c2f972174efd11271345dc0ccc86164784988bd414c9c5a3274`

---

## 4. PatchCore Training & Calibration *(Unsupervised Normal-Only Fit & Validation Calibration)*

To prevent cross-protocol leakage identified in Phase 4E.1 (where Protocol A PatchCore memory banks overlapped with held-out Protocol B test normal images), three **Protocol-B-isolated PatchCore models** were built under `artifacts/models/patchcore_protocol_b/`:

- **Architecture & Feature Extraction:** Verified ImageNet-pretrained `ResNet18` intermediate feature extraction (`Layer2 + Layer3`), bilinear feature alignment to `(32, 32)` spatial grid (`1,024` patches/image), feature dimension **`384`**, input resolution **`256x256` RGB**.
- **Coreset Subsampling & Scoring:** Greedy K-Center coreset subsampling with `sampling_ratio=0.01`, `random_state=42`, and `max` nearest-neighbor k-NN Euclidean distance anomaly scoring (`chunk_size=256`).
- **Unsupervised Training & Calibration Separation:** Memory-bank fitting uses **exclusively Protocol B normal training samples** (`is_anomalous=False`). Threshold calibration uses **exclusively Protocol B normal validation samples** via empirical quantile estimation (`quantile_method="linear"`). PatchCore is an unsupervised one-class memory-bank method and does **not** use gradient-based epochs or supervised defect loss.

| Metric | Bottle | Metal Nut | Tile |
|---|---:|---:|---:|
| Normal Training Images | 160 | 169 | 184 |
| Source Patches | 163,840 | 173,056 | 188,416 |
| Coreset Patches | 1,638 | 1,731 | 1,884 |
| Validation Normal Images | 34 | 36 | 39 |
| Calibrated Threshold | 3.8991168642 | 4.9338255644 | 4.8228592014 |
| Fitting Time (seconds) | 176.23 | 192.01 | 231.38 |
| Observed Calibration Exceedance | 2.94% | 2.78% | 2.56% |

### Protocol B PatchCore Model Artifacts & Verified SHA-256 Checksums
- **Bottle** (`artifacts/models/patchcore_protocol_b/patchcore_bottle.pt`): `b8ae67214233fe7bdb98abefb8765eef55987866f8d44ef2d94dd9317277332d`
- **Metal Nut** (`artifacts/models/patchcore_protocol_b/patchcore_metal_nut.pt`): `39193a2133bdac197f65b7987bf22ba38b03822d22a3a04b0a5da3be30abee76`
- **Tile** (`artifacts/models/patchcore_protocol_b/patchcore_tile.pt`): `db271ea9246b43af621df92d5024b11ef1dc2556815f48d1d7ce19e57f81a36a`

> [!IMPORTANT]
> **Calibration Sample-Size Limitation:** The calibration target was a **nominal false-positive rate (FPR) of 1% (`0.01`)**. However, because the available Protocol B normal validation sets contain only $N = 34\text{--}39$ images, the discrete empirical quantile step is $1/N \approx 2.56\%\text{--}2.94\%$. Consequently, the **observed empirical exceedance on validation normals** was **2.94%** (`bottle`, `1/34`), **2.78%** (`metal_nut`, `1/36`), and **2.56%** (`tile`, `1/39`)—not 1.00%.

---

## 5. Protocol B Held-Out Test Dataset *(Test Split Provenance)*

Evaluation ran once on the frozen held-out Protocol B manifest (`data/splits/protocol_b_supervised_unet/test_manifest.json`, SHA-256: `cb62efa3403dc90cfad648b0e4b58832df514c08d8705c7f8bec94808d5829b1`):

| Category | Normal | Defective | Total |
|---|---:|---:|---:|
| Bottle | 35 | 10 | 45 |
| Metal Nut | 37 | 15 | 52 |
| Tile | 40 | 12 | 52 |
| Total | 112 | 37 | 149 |

The Protocol B test dataset was used **solely** for the authorized final comparative benchmark and was **never** used for training, memory-bank construction, calibration, threshold selection, or hyperparameter tuning.

---

## 6. PatchCore Held-Out Test Results *(Test Split Only)*

Evaluated using the frozen Protocol B validation thresholds (`3.8991`, `4.9338`, `4.8229`):

| Metric | Bottle | Metal Nut | Tile |
|---|---:|---:|---:|
| Image AUROC | 1.0000 | 0.9964 | 0.8812 |
| Pixel AUROC | 0.9805 | 0.9654 | 0.8780 |
| Pixel AP | 0.7326 | 0.7398 | 0.1724 |
| AUPRO | 0.9676 | 0.9384 | 0.7440 |
| Image Precision | 1.0000 | 1.0000 | 1.0000 |
| Image Recall | 1.0000 | 0.6667 | 0.1667 |
| Image F1 | 1.0000 | 0.8000 | 0.2857 |
| Normal FPR | 0.0000 | 0.0000 | 0.0000 |

---

## 7. U-Net Held-Out Test Results *(Test Split Only)*

Evaluated using the frozen Phase 4D.9 validation thresholds (`0.60`, `0.55`, `0.75`):

| Metric | Bottle | Metal Nut | Tile |
|---|---:|---:|---:|
| Frozen Threshold | 0.60 | 0.55 | 0.75 |
| Image AUROC | 1.0000 | 1.0000 | 1.0000 |
| Pixel AUROC | 0.9042 | 0.9882 | 0.9833 |
| Pixel AP | 0.8774 | 0.9819 | 0.9697 |
| AUPRO | 0.9246 | 0.9509 | 0.9526 |
| Micro Dice | 0.8876 | 0.9747 | 0.9417 |
| Micro IoU | 0.7979 | 0.9507 | 0.8898 |
| Pixel Precision | 0.9387 | 0.9819 | 0.9519 |
| Pixel Recall | 0.8418 | 0.9676 | 0.9316 |
| Defect Mean Dice | 0.8856 | 0.9141 | 0.9067 |
| Defect Mean IoU | 0.8021 | 0.8473 | 0.8363 |
| Normal FP Area | 0.0000% | 0.0009% | 0.0233% |

*(Note: U-Net `Image AUROC` is computed threshold-free using `max(probability_map)` across the `256x256` output map.)*

---

## 8. Macro Comparison *(Protocol B Test Split — Three-Category Unweighted Mean, 3/3 Defined)*

| Metric | PatchCore | U-Net |
|---|---:|---:|
| Image AUROC | 0.9592 | 1.0000 |
| Pixel AUROC | 0.9413 | 0.9586 |
| Pixel AP | 0.5482 | 0.9430 |
| AUPRO | 0.8833 | 0.9427 |

**Interpretation:** Across the 3-category unweighted macro means on Protocol B, **U-Net achieved stronger overall ranking and localization metrics** (`Pixel AP` `0.9430` vs `0.5482`, `AUPRO` `0.9427` vs `0.8833`, `Image AUROC` `1.0000` vs `0.9592`). PatchCore performed very strongly on rigid/centered object categories—especially `bottle` (`1.0000` Image AUROC, `0.9805` Pixel AUROC, `0.9676` AUPRO, `100%` Precision/Recall) and `metal_nut` (`0.9964` Image AUROC, `0.9654` Pixel AUROC)—but degraded substantially on the textured surface category `tile` (`Pixel AP` `0.1724`, `AUPRO` `0.7440`, `Image Recall` `0.1667`).

---

## 9. Failure Analysis *(Protocol B Test Split)*

### PatchCore Failure Patterns
- **Zero Normal False Positives:** Across all `112` normal test images (`35` bottle, `37` metal_nut, `40` tile), PatchCore produced **`0` false positives** (`Normal FPR = 0.0000` across every category).
- **Defective Image False Negatives (`0` Bottle, `5` Metal Nut, `10` Tile):**
  - `bottle`: **`0` false negatives** (`10/10` defective bottles detected).
  - `metal_nut`: **`5` false negatives** (`1` `color` and `4` fine `scratch` defects scored `4.5479–4.8619`, below frozen threshold `4.9338`).
  - `tile`: **`10` false negatives** (`2/2` `crack` defects were detected, while `10` defects across `glue_strip`, `gray_stroke`, `oil`, and `rough` scored `3.9758–4.6428`, below frozen threshold `4.8229`). Natural background texture variation in normal `tile` images shifts the 99th-percentile nominal threshold upward, masking subtler textured/surface anomalies whose k-NN patch distances fall within nominal variance.

### U-Net Failure Patterns
- **Substantive Pixel Overlap on All 37 Defective Test Samples:** All `37 / 37` defective test images achieved nonzero true-positive pixel overlap against ground-truth masks at the frozen pixel thresholds:
  - Minimum true-positive pixel count: **`711` pixels** (`metal_nut/test/color/005.png`, image Dice `0.8904`).
  - Minimum defective-image Dice: **`0.7239`** (`bottle/test/broken_large/003.png`, `10,542` TP pixels).
- **Minor Normal-Image False Positives:** `2` normal `metal_nut` test images (`10–12` FP pixels) and `2` normal `tile` test images (notably `608` FP pixels / `0.9277%` on `tile/train/good/034.png` and `4` FP pixels on `tile/train/good/124.png`) showed localized false-positive pixels; `bottle` had `0.0000%` normal FP area.
- **Important Methodological Clarification:** Having `tp_pixels >= 711` (`0` defective images with `tp_pixels == 0`) confirms localized mask overlap at the frozen **pixel segmentation threshold**—it must **not** be conflated with a separately calibrated image-level PASS/FAIL classification threshold, which U-Net does not currently calibrate independently.

---

## 10. Final Engineering Conclusion

1. **Stronger Supervised Performance Under Protocol B:** Supervised U-Net achieved consistently higher macro pixel ranking (`Pixel AP` `0.9430` vs `0.5482`), per-region localization (`AUPRO` `0.9427` vs `0.8833`), and thresholded segmentation precision/recall across both object and textured categories when labeled defective training masks are available.
2. **Role of Unsupervised PatchCore:** PatchCore provides a label-efficient, anomaly-detection baseline requiring zero defective training examples. On structured/non-textured parts (`bottle`, `metal_nut`), PatchCore approaches high AUROC (`1.0000`, `0.9964`), whereas conservative 99th-percentile nominal calibration yielded `0` false positives at the cost of reduced defect recall on `metal_nut` (`0.6667`) and textured `tile` (`0.1667`).
3. **Deployment & Architecture Trade-offs:** Model selection for operational inspection should not depend on accuracy/AUROC scores alone; engineering decisions must also weigh labeled-defect availability for new SKUs, defect-level recall vs. false-alarm tolerance, CPU/GPU latency and memory footprint, sensitivity to lighting/domain shift, and calibrated image-level decision policies.
4. **Not a Production-Readiness Certification:** These Protocol B offline benchmark results establish model performance and comparative baseline integrity only—they do not certify production SLA readiness, out-of-distribution robustness, or end-to-end backend/API operational qualification.

---

## 11. Evaluation Integrity & Governance Evidence

- **Held-Out Evaluation Scope:** Exactly **`149`** Protocol B test samples (`data/splits/protocol_b_supervised_unet/test_manifest.json`), strictly disjoint from Protocol B train and validation splits (`verify_splits_disjoint` passed).
- **Automated Test Verification:** Full relevant verification and regression suite (`tests/test_protocol_b_patchcore_and_comparative.py`, `tests/test_unet_checkpoint_threshold_hardening.py`, `tests/test_unet.py`, `tests/test_patchcore.py`, `tests/test_preprocessing_and_pipeline.py`, `tests/test_dataset_validation.py`) executed unfiltered with **`169 passed, 0 failed, 0 deselected`** (including `test_manifest_leakage_safeguards`).
- **Immutability Confirmed:** Zero test-driven retraining, zero test-driven threshold tuning, zero model/checkpoint edits, and zero dataset manifest modifications occurred.
- **Notebook Preservation:** `notebooks/patchcore/01_patchcore_experiments.ipynb` SHA-256 remained unchanged (`6083c937df7df521765de197605d1064ba1aaf4dab71642556f930b8a9dfc34e`).
- **Provenance Audit (Phase 4E.2C):** Verified that all `149 / 149` records in `protocol_b_failure_analysis.json` and `protocol_b_evaluation_manifest.json` match `test_manifest.json` (`split="test"`) 1:1 by path and SHA-256 with **`0`** train or validation records (`<cat>/train/good/` filenames reflect MVTec AD's original raw folder layout preserved on disk, not Protocol B split assignment).

---

## Appendix — Metric Glossary

- **AUROC (Area Under the ROC Curve):** Threshold-free ranking metric measuring probability that a randomly chosen positive (defective) sample/pixel receives a higher continuous score than a negative (normal) one across all thresholds (`0.5` = random, `1.0` = ideal). Not equivalent to classification accuracy.
- **Pixel AP (Average Precision / PR-AUC):** Area under the precision-recall curve across all pixels; strongly penalizes false positives under severe defect/normal class imbalance.
- **Dice / F1 Score ($\frac{2 \cdot TP}{2 \cdot TP + FP + FN}$):** Harmonic mean of precision and recall at a fixed binary threshold (`micro_dice` pools TP/FP/FN across all dataset pixels; `defect_mean_dice` averages per-image Dice over defective images only).
- **IoU (Intersection over Union / Jaccard Index, $\frac{TP}{TP + FP + FN}$):** Ratio of overlapping defect area to the union of predicted and ground-truth defect areas (`micro_iou` global; `defect_mean_iou` per defective image).
- **AUPRO (Area Under Per-Region Overlap Curve, FPR $\le 0.30$):** Integrates mean per-connected-component recall against nominal false-positive rate up to `max_fpr=0.30` (normalized to `[0, 1]`), weighting small and large defect regions equally.
