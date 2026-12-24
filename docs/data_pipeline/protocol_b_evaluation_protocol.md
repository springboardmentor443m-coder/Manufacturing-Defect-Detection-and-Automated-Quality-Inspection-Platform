# VisionInspect AI — Protocol B Comparative Evaluation Protocol & Freeze Design

**Document ID:** VIA-EVAL-PRO-001  
**Version:** 1.0.0-draft (Proposed — Pending Phase 4E.1 Review & Authorization)  
**Phase:** Phase 4E.1 — Protocol B Evaluation Design & Freeze Readiness Audit  
**Branch:** `shrikrishna-chavan`  
**Status:** Proposed Design (Test Evaluation **NOT** Executed)

---

## 1. Purpose & Scope
This document defines the proposed, leakage-safe comparative evaluation protocol for VisionInspect AI's independent category models (`bottle`, `metal_nut`, `tile`) across:
- **PatchCore** (`src/models/patchcore/`) — Unsupervised / one-class anomaly detection & localization (`ResNet18` Layer2+Layer3 embeddings, greedy k-center coreset memory bank, Euclidean k-NN scoring).
- **ResNet18 U-Net** (`src/models/unet/`) — Supervised pixel-level defect segmentation (`ResNet18` encoder + bilinear U-Net decoder, category-isolated checkpoints in `artifacts/models/unet/<category>/`).

> [!IMPORTANT]
> This design document contains **zero** held-out test metrics and **zero** inspection of `test_manifest.json`. It establishes the verification and freeze rules required before any test evaluation is authorized.

---

## 2. Critical Cross-Protocol Leakage Audit (Permitted Manifests Only)
By set comparison strictly between `data/splits/protocol_a_patchcore/{train,val}_manifest.json` and `data/splits/protocol_b_supervised_unet/{train,val}_manifest.json`:

| Category | Protocol A Train Normal (`PA_train`) | `PA_train` in PB Train/Val | **`PA_train` Displaced into PB Test (Leakage if Uncorrected)** | `PA_val` in PB Test |
|---|---:|---:|---:|---:|
| `bottle` | 167 | 145 | **22** | 7 |
| `metal_nut` | 176 | 147 | **29** | 4 |
| `tile` | 184 | 153 | **31** | 4 |

**Consequence:** Existing `artifacts/models/patchcore/patchcore_<cat>.pt` models were fitted on `PA_train` and calibrated on `PA_val`. Evaluating those unmodified Protocol A artifacts on Protocol B `test_manifest.json` would evaluate them on `22`/`29`/`31` normal images that exist inside their own memory banks.
- **Required Protocol Decision (Pre-Execution Blocker):** Before executing Protocol B comparative evaluation, authorize a **Protocol-B-Isolated PatchCore Evaluation Run** (fitting temporary/separate PatchCore memory banks exclusively on `protocol_b_supervised_unet/train_manifest.json` normal records [`is_anomalous == False`: `160` bottle, `169` metal_nut, `184` tile] and calibrating thresholds strictly on `protocol_b_supervised_unet/val_manifest.json` normal records [`34` bottle, `36` metal_nut, `39` tile]), while preserving `artifacts/models/patchcore/` untouched.

---

## 3. Common Protocol B Evaluation Contract

### A. Evaluation Population
- **Approved Categories:** `bottle`, `metal_nut`, `tile` (evaluated strictly per category; no cross-category pooling of checkpoints or thresholds).
- **Held-Out Split:** `data/splits/protocol_b_supervised_unet/test_manifest.json` *(exact record counts & subtype breakdowns **BLOCKED** until Phase 4E test authorization)*.
- **Evaluation Units:**
  - *Image-level unit:* Single standardized `256x256` RGB image paired with `is_anomalous` (`0=normal`, `1=anomalous`).
  - *Pixel-level unit:* `256x256` grid pixels (`65,536` px/image) paired with binary ground-truth mask in `{0.0, 1.0}` (`MaskProcessor` `NEAREST` resize; all-zero `(1, 256, 256)` tensor for normal images).

### B. Common Preprocessing & Mask Alignment
- Images: `ImagePreprocessor` (`ImagePreprocessConfig(target_size=(256, 256), mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))`, `BILINEAR`). Zero augmentation (`is_train=False`).
- Masks: `MaskProcessor` (`MaskPreprocessConfig(target_size=(256, 256))`, `NEAREST`, strictly binary `{0.0, 1.0}`).

### C. Shared & Model-Specific Metrics
- **Directly Comparable Pixel Ranking Metrics (Threshold-Free):**
  - `pixel_auroc` (`sklearn.metrics.roc_auc_score` over flattened binary GT pixels vs continuous anomaly map / U-Net sigmoid probability map; `None` if single pixel class).
  - `pixel_ap` (`sklearn.metrics.average_precision_score` / PR-AUC over flattened pixels; `None` if single pixel class).
  - `aupro` (`compute_aupro(..., max_fpr=0.30, num_thresholds=1000)` over 8-connected GT defect regions and nominal background pixels). *Note: requires invoking `compute_aupro` on U-Net probability maps using the identical function in `src/models/patchcore/evaluation.py`.*
- **Model-Specific Metrics (Do Not Fabricate Cross-Model Equivalents Without Calibration):**
  - *PatchCore:* `image_auroc` (`max(patch_scores)` image score), calibrated nominal exceedance / image-level operating point (`decision_policy="CALIBRATED_NOMINAL_QUANTILE"`).
  - *U-Net:* `micro_dice`, `micro_iou`, `pixel_precision`, `pixel_recall`, `pixel_f1`, `defect_mean_dice`, `defect_mean_iou`, `normal_fp_area_pct`, plus collapse/saturation/non-finite flags.

### D. Threshold Policy (Validation-Only)
- **U-Net:** Frozen category-specific validation thresholds from `artifacts/reports/unet/<category>/validation_metrics.json` cross-checked against `threshold_sweep.json`: `bottle=0.60`, `metal_nut=0.55`, `tile=0.75`. Never tuned on test data; never fall back to `0.50`.
- **PatchCore:** Statistical nominal-only quantile threshold (`CalibrationConfig(nominal_fpr_target=0.01, quantile_method="linear")`) calibrated strictly on validation normal images (`Protocol B val` normal subset if using Protocol-B-isolated PatchCore, or documented Protocol A calibration if authorized with leakage disclosure). Never assumes Protocol A thresholds transfer directly to Protocol-B-refitted memory banks.

### E. Aggregation & Precision Rules
- **Per-Category Reporting:** Mandatory primary table showing every metric for `bottle`, `metal_nut`, and `tile` individually so weak categories cannot be masked.
- **Macro Average:** Unweighted arithmetic mean across approved categories where the metric is defined (`not None`), explicitly excluding `None` entries and documenting `n_defined / 3`.
- **Micro Aggregation:** Only for pixel confusion-matrix totals (`TP, FP, FN, TN`) within a category (`SegmentationMetricTracker`)—or if reported globally, alongside per-category values. Never average per-category AUROCs and call them micro AUROC.
- **Empty / Single-Class Edge Cases:** Undefined `image_auroc`, `pixel_auroc`, `pixel_ap`, `aupro`, `defect_mean_dice`, or `defect_mean_iou` must return `null` (`None`), never `0.0` or `1.0`. All-empty pixel Dice/IoU behavior (`1.0` when `2*TP+FP+FN==0`) must not occur on test splits containing defects.
- **Precision:** Store full IEEE-754 floats in JSON artifacts; format tables to `4` decimal places (ratios/AUROC/AP/Dice/IoU) and `4` decimals for `normal_fp_area_pct` (`%`).

### F. Mandatory Reproducibility Metadata
Every final evaluation JSON report must record:
- Model artifact path + SHA-256 (`unet_<cat>.pt` / `patchcore_<cat>.pt`)
- Calibration artifact path + SHA-256 (`validation_metrics.json` + `threshold_sweep.json` / `calibrated_thresholds.json`)
- Dataset protocol (`protocol_b_supervised_unet`), split (`test`), and manifest SHA-256
- Exact `ImagePreprocessConfig` and `MaskPreprocessConfig`
- Code Git commit SHA / dirty status & evaluation timestamp (UTC)
- Python, PyTorch, torchvision, NumPy, SciPy, scikit-learn versions, device (`cpu`/`cuda`), and seed (`42`)
- Metric configuration (`aupro max_fpr=0.30, num_thresholds=1000`, U-Net per-category calibrated thresholds)
