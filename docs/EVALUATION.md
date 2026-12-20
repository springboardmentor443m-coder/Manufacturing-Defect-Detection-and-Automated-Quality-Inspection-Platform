# MVTec AD evaluation

## Method and data split

The local `datasets/mvtec_anomaly_detection` directory contains all 15 MVTec AD product categories. The patch kNN anomaly model uses only `train/good` images. It caps the normal training set at 180 images per category for this laptop. The first 80% of selected normal images fit its patch bank; the remaining normal images calibrate its anomaly threshold. All `test` images are reserved for anomaly evaluation. Ground-truth masks, where provided, are used only to measure mask IoU. The mask is coarse because the detector scores 16 by 16 pixel patches on 256 by 256 images.

The optional image-level defect classifier uses labels from the MVTec `test/<defect_type>` folders because MVTec has no separate labeled defect training folder. It makes a stratified 75/25 split of those defect images. The 25% validation images are never used to fit the classifier. Its validation accuracy and macro F1 are separate from the anomaly detector metrics. The classifier has no unknown-defect class and its score is not calibrated. It does not control the pass/fail decision. Region-level labels remain heuristic.

These are measured research dataset results, not industrial acceptance figures. No object-detection mAP is reported because this system does not implement an object detector. Image average precision is an image-level anomaly ranking metric, not mAP.

## Measured category results

Results are generated from saved `backend/data/models/*.json` metadata. Each trained category also appears in the application's Model management page. The local dataset and model files are ignored by Git.

| Category | Test images | Anomaly accuracy | Anomaly F1 | Mask IoU | Classifier validation images | Classifier accuracy | Classifier macro F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| bottle | 83 | 74.7% | 80.4% | 7.7% | 16 | 75.0% | 74.4% |
| cable | 150 | 53.3% | 45.3% | 5.1% | 23 | 69.6% | 68.2% |
| capsule | 132 | 53.0% | 62.2% | 6.1% | 28 | 50.0% | 46.9% |
| carpet | 117 | 59.0% | 68.0% | 13.0% | 23 | 73.9% | 71.7% |
| grid | 78 | 62.8% | 67.4% | 6.3% | 15 | 46.7% | 44.2% |
| hazelnut | 110 | 83.6% | 85.5% | 26.8% | 18 | 77.8% | 77.1% |
| leather | 124 | 75.0% | 85.6% | 15.6% | 23 | 78.3% | 77.3% |
| metal_nut | 115 | 28.7% | 33.9% | 1.7% | 24 | 79.2% | 79.6% |
| pill | 167 | 57.5% | 66.7% | 12.2% | 36 | 47.2% | 48.4% |
| screw | 160 | 41.3% | 39.7% | 2.4% | 30 | 33.3% | 31.0% |
| tile | 117 | 95.7% | 96.9% | 22.8% | 21 | 90.5% | 91.0% |
| toothbrush | 42 | 88.1% | 90.9% | 17.7% | — | — | — |
| transistor | 100 | 56.0% | 29.0% | 0.8% | 10 | 70.0% | 69.2% |
| wood | 79 | 74.7% | 80.0% | 14.9% | 15 | 80.0% | 78.7% |
| zipper | 151 | 49.7% | 53.7% | 6.8% | 30 | 40.0% | 35.3% |

The toothbrush category has one labeled defect class (`defective`), so a multi-class defect type classifier cannot be evaluated. The anomaly model still covers toothbrush inspection.

## Lightweight method comparison

The reproducible `python -m app.benchmark ../datasets/mvtec_anomaly_detection metal_nut` command fits an Isolation Forest on normal patch features and calibrates its threshold using held-out normal images. It does not replace any deployed model. On the same 115 `metal_nut` test images:

| Method | Accuracy | F1 | Image average precision | Mean processing time |
|---|---:|---:|---:|---:|
| Deployed patch kNN | 28.7% | 33.9% | 75.2% | 93.4 ms |
| Patch Isolation Forest baseline | 21.7% | 15.1% | 70.8% | 51.1 ms |

The Isolation Forest is faster but detects fewer defects at its normal-only calibrated threshold, so the deployed model remains patch kNN. Both results are too weak for automated product rejection on `metal_nut`.

## Limitations and next validation

- Several anomaly results are weak, especially for categories with variable pose or small defects. The detector needs a stronger visual representation and product-specific threshold study before real quality decisions.
- Severity uses the mentor's specified 30/25/25/20 weights, but defect size and critical location are coarse image-based estimates. The confidence value is a heuristic threshold-distance score.
- Test on site-specific images, lighting, camera optics, defect prevalence and failure costs before setting operational thresholds.
- Docker, PostgreSQL and concurrent production workloads were not exercised on this machine because the Docker daemon was unavailable.
