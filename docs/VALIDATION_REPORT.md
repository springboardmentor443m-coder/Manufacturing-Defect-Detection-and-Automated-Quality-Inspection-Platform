# VisionInspect AI: Model Validation Report

Generated 2026-11-06T14:46:41+00:00 by `backend/scripts/validate.py` on the full **MVTec AD test split** (1,725 images, 15 product categories). The raw numbers are in `backend/models/validation.json`.

## Summary: performance metrics from the brief

| Group | Metric | Result |
|---|---|--:|
| AI model performance | **Defect detection accuracy** (pooled over all test images) | **84.3%** |
| | Precision (mean of 15) | 98.4% |
| | Recall (mean of 15) | 82.2% |
| | F1-score (mean of 15) | 88.3% |
| | **mAP** (mean average precision across the 15 categories) | **98.9%** |
| | Image AUROC / pixel AUROC (mean) | 96.7% / 97.4% |
| Manufacturing performance | **Inspection automation rate** (flagged parts decided without manual review) | **86.6%** |
| | **Defect identification accuracy** (share of real defects detected) | **79.7%** |
| | **False defect detection rate** (good parts wrongly flagged) | **3.2%** (15 of 467) |
| | Defect type classification accuracy (5-fold CV, 72 types) | 82.7% (macro-F1 82.5%) |
| Localisation | Real defects hit by a predicted region | 82.0% |
| | Predicted regions that touch a real defect | 83.7% |
| | Defect size error, typical factor (**held-out**, 5-fold) | ×3.31 raw → **×1.55** calibrated |
| System | Model inference (backbone + scoring, 224 px, CPU) | 67 ms/image |

System-level speed, response times and concurrency are in `docs/PERFORMANCE.md`.

## By category

| Category | Test (defective) | AP | Precision | Recall | F1 | False-detect | Loc. hit | Type acc. (CV) | Automation | Size error raw→held-out |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| `bottle` | 83 (63) | 100.0 | 100.0 | 98.4 | 99.2 | 0.0 | 98.4 | 85.7 | 100.0 | ×3.12 → ×1.24 |
| `cable` | 150 (92) | 99.2 | 100.0 | 75.0 | 85.7 | 0.0 | 75.0 | 87.0 | 98.6 | ×1.73 → ×1.48 |
| `capsule` | 132 (109) | 99.2 | 100.0 | 55.0 | 71.0 | 0.0 | 55.0 | 78.9 | 78.3 | ×6.25 → ×1.88 |
| `carpet` | 117 (89) | 99.1 | 96.5 | 93.3 | 94.9 | 10.7 | 93.3 | 87.6 | 90.7 | ×4.08 → ×2.01 |
| `grid` | 78 (57) | 97.6 | 100.0 | 50.9 | 67.4 | 0.0 | 50.9 | 52.6 | 89.7 | ×4.84 → ×1.78 |
| `hazelnut` | 110 (70) | 100.0 | 100.0 | 95.7 | 97.8 | 0.0 | 95.7 | 90.0 | 95.5 | ×4.22 → ×1.64 |
| `leather` | 124 (92) | 100.0 | 98.9 | 100.0 | 99.5 | 3.1 | 100.0 | 95.7 | 65.6 | ×20.3 → ×2.0 |
| `metal_nut` | 115 (93) | 99.8 | 97.9 | 98.9 | 98.4 | 9.1 | 98.9 | 97.9 | 92.5 | ×1.8 → ×1.33 |
| `pill` | 167 (141) | 98.5 | 98.8 | 58.2 | 73.2 | 3.9 | 56.7 | 71.6 | 71.1 | ×2.51 → ×1.9 |
| `screw` | 160 (119) | 95.4 | 100.0 | 50.4 | 67.0 | 0.0 | 48.7 | 72.3 | 58.3 | ×6.13 → ×1.52 |
| `tile` | 117 (84) | 99.9 | 98.7 | 89.3 | 93.8 | 3.0 | 89.3 | 95.2 | 92.1 | ×1.83 → ×1.52 |
| `toothbrush` | 42 (30) | 97.3 | 92.6 | 83.3 | 87.7 | 16.7 | 83.3 | n/a (1 type) | 81.5 | ×4.73 → ×1.55 |
| `transistor` | 100 (40) | 99.6 | 97.4 | 95.0 | 96.2 | 1.7 | 95.0 | 80.0 | 97.4 | ×2.74 → ×1.49 |
| `wood` | 79 (60) | 99.8 | 96.7 | 98.3 | 97.5 | 10.5 | 98.3 | 85.0 | 91.8 | ×3.31 → ×1.93 |
| `zipper` | 151 (119) | 98.6 | 98.2 | 91.6 | 94.8 | 6.2 | 91.6 | 80.7 | 95.5 | ×2.73 → ×1.45 |

## Method

- **Detection** (PatchCore, ResNet-18): trained only on `train/good`. The thresholds are calibrated on 10% of the good images that were held back, with no defect labels used. Evaluated on the full test split.
- **mAP:** image-level average precision (area under the precision–recall curve) for each category, then averaged over the 15 categories. Each category is one "class" of inspection task.
- **Localisation hit:** a defective test image counts as a hit when at least one predicted region box overlaps its ground-truth defect mask.
- **Classification:** stratified 5-fold cross-validation over the labelled defect images, so every image is scored by a model that didn't train on it.
- **Automation rate:** the share of flagged parts whose decision is automatic. That means confidence of at least 70 and a severity that isn't Medium, since Medium is always reviewed.
- **Size calibration:** fitted on 4 folds and measured on the 5th. That makes this a held-out estimate, unlike the in-sample figure reported in Milestone 3.

## Limitations

- The detection threshold is calibrated on good parts only. That keeps false alarms very low, but costs recall on subtle defects (screw, grid, capsule, pill).
- Logical defects, such as cable `cable_swap`, are hard for a patch-based detector because each patch looks normal on its own.
- Defect-type labels exist only in MVTec's test split. The classifier's reported accuracy is cross-validated, but the deployed classifier was fitted on all of them.
