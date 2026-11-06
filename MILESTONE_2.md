# Milestone 2 (Weeks 3 & 4): Image Processing & Defect Detection

**Project:** VisionInspect AI, a platform for manufacturing defect detection and quality inspection
**Branch:** `milestone-2`, built on top of `milestone-1`

---

## 1. Requirements from the brief and where each one is done

| # | Milestone 2 requirement | Status | Where |
|---|---|:-:|---|
| 1 | Implement image preprocessing pipelines | ✅ | `backend/app/services/preprocessing.py`, **Processing Lab** page |
| 2 | Generate image quality analysis reports | ✅ | `backend/app/services/reports.py`, **Quality Reports** page, CSV export |
| 3 | Build image analytics workflows | ✅ | Features extracted for every image at intake → reports, outlier detection, recommendations |
| 4 | Train defect detection models | ✅ | `backend/app/ml/patchcore.py`, `ml/service.py`, `scripts/train_detector.py`: **15 models trained on MVTec AD** |
| 5 | Generate defect predictions | ✅ | `backend/app/services/inspection.py`: verdict, score, heatmap and defect boxes per image |
| 6 | Build inspection monitoring dashboards | ✅ | **Inspection Monitor**, **Detection Models**, and detection results in the batch view and Line Camera |

### Evaluation criteria for Milestone 2 (Week 4)

| Criterion | Status |
|---|:-:|
| Image processing and defect detection workflows implemented | ✅ |
| Defect prediction engine functional | ✅ (checked end to end: 40 of 40 real bottle images classified correctly) |
| Inspection reports generated successfully | ✅ (quality report in the app, plus CSV) |
| Computer vision models integrated | ✅ (PatchCore with a ResNet-18 backbone, one model per product) |

---

## 2. Module 3: Image Processing

### Preprocessing pipeline (`services/preprocessing.py`)
The steps are configurable, and every intermediate stage is returned so you can inspect it:

| Step | Options |
|---|---|
| Resize | Longest side 0 to 2048 px (area interpolation) |
| **Noise removal** | median 3×3 · Gaussian σ1 · **bilateral** (smooths noise but keeps edges; the default) · **non-local means** |
| **Enhancement** | **CLAHE** on the L channel in LAB colour space, so colours are kept (the default) · histogram equalisation · gamma correction |
| Sharpening | Unsharp mask (optional) |
| Edge map | Canny, for visual inspection |

### Feature extraction
Every image accepted at intake gets these measurable features, stored in `inspection_images.features`:

| Feature | Method |
|---|---|
| Brightness, contrast, dynamic range | Grey-level mean, standard deviation, and 1st–99th percentile spread |
| Sharpness | Variance of the Laplacian |
| **Noise σ** | Immerkær's fast noise estimator |
| Entropy | Shannon entropy of the grey-level histogram |
| Edge density | Share of Canny edge pixels |
| Gradient energy | Mean Sobel gradient strength |
| Colourfulness | Hasler & Süsstrunk metric |
| Histogram | A 16-bin grey-level histogram |

Images ingested before Milestone 2 get their features filled in automatically the first time a report covers them.

### Image quality analysis report (`services/reports.py`)
A report can cover **all images, one product category, or one batch**. It includes:
- validation outcomes and the issues found
- for each metric: mean, standard deviation, min, and the 5th, 25th, 50th, 75th and 95th percentiles and max, plus a 20-bin histogram
- a per-category comparison table
- **statistical outliers**, found with a median-based z-score above 3.5
- detection summary: defect rate and latency
- **automatic recommendations**, such as "check lens focus" or "enable the NL-means denoising step"
- a **CSV export** with one row per image, covering every feature and prediction

---

## 3. Module 4: Defect Detection

### Why PatchCore
The brief lists anomaly detection, object detection and defect localisation. MVTec AD's training split contains **only defect-free images**, as on a real production line, where defects are rare and unpredictable. So the right approach is **unsupervised anomaly detection**. PatchCore (Roth et al., CVPR 2022) is the standard high-performing method on this benchmark, and it runs on a CPU.

### How it works (`ml/patchcore.py`)
1. **Features:** an ImageNet-pretrained **ResNet-18** turns each image (224×224) into a 28×28 grid of 384-dimensional patch descriptors. These come from layer2 and layer3, with 3×3 neighbourhood averaging so each patch also reflects its surroundings.
2. **Memory bank:** patch descriptors from the defect-free training images are thinned out with **greedy k-center coreset selection** on a random 128-dimensional projection, keeping 2%, about 1,600 patches. A random cap of 80,000 patches before selection keeps memory use on this 8 GB laptop under about 300 MB.
3. **Scoring:** each test patch is compared with its nearest memory-bank neighbour. The distances form the **anomaly heatmap**, which is upscaled and smoothed with σ = 4, and the largest distance is the **image anomaly score**.
4. **Thresholds are calibrated without seeing any defects.** 10% of the training images (at least 3) are held out and never added to the memory bank:
   - **Image threshold** = mean + 3σ of the held-out good scores
   - **Pixel threshold** = 99.9th percentile of the held-out good heatmap pixels
5. **Localisation:** heatmap pixels above the pixel threshold are cleaned up with a morphological opening and grouped into connected regions. Any region covering at least 0.1% of the image becomes a **bounding box** with its peak score.
6. **Normalised score:** 0–100, where **50 = the decision threshold**, so results are comparable across products.

### The prediction engine (`services/inspection.py`)
- **Run inspection** on any batch, or set the Line Camera to inspect automatically, starts a background worker. The UI shows live progress.
- For each image it stores a `defect_predictions` row: verdict, raw and normalised score, threshold, **defect regions**, a **transparent heatmap PNG**, inference time and model version. The image is then marked `inspected`.
- Images rejected at intake are skipped. One failing image doesn't stop the rest of the batch.
- Models are cached in memory, least-recently-used first (3 at a time). You can train from the UI; only one training job runs at a time.

---

## 4. Results on MVTec AD (all 15 categories)

Each model was trained on that category's `train/good` images, with 10% held back for calibration, and evaluated on the **full test split** (1,725 images, 1,258 of them defective). Every number below uses the threshold that was calibrated **without any defect labels**.

| Category | Train / test images | Image AUROC | Pixel AUROC | AP | Precision | Recall | F1 | ms/img |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| `bottle` | 189 / 83 | 100.0 | 98.1 | 100.0 | 100.0 | 98.4 | 99.2 | 52.7 |
| `cable` | 202 / 150 | 98.5 | 98.3 | 99.2 | 100.0 | 75.0 | 85.7 | 57.1 |
| `capsule` | 198 / 132 | 96.5 | 98.5 | 99.2 | 100.0 | 55.0 | 71.0 | 69.4 |
| `carpet` | 252 / 117 | 96.6 | 98.8 | 99.1 | 96.5 | 93.3 | 94.9 | 70.6 |
| `grid` | 238 / 78 | 92.9 | 95.1 | 97.6 | 100.0 | 50.9 | 67.4 | 73.0 |
| `hazelnut` | 352 / 110 | 100.0 | 98.6 | 100.0 | 100.0 | 95.7 | 97.8 | 65.3 |
| `leather` | 221 / 124 | 100.0 | 99.0 | 100.0 | 98.9 | 100.0 | 99.5 | 62.6 |
| `metal_nut` | 198 / 115 | 99.2 | 98.2 | 99.8 | 97.9 | 98.9 | 98.4 | 83.4 |
| `pill` | 241 / 167 | 92.0 | 97.1 | 98.5 | 98.8 | 58.2 | 73.2 | 108.9 |
| `screw` | 288 / 160 | 86.9 | 98.1 | 95.4 | 100.0 | 50.4 | 67.0 | 66.4 |
| `tile` | 207 / 117 | 99.7 | 94.0 | 99.9 | 98.7 | 89.3 | 93.8 | 58.9 |
| `toothbrush` | 54 / 42 | 93.6 | 98.9 | 97.3 | 92.6 | 83.3 | 87.7 | 55.6 |
| `transistor` | 192 / 100 | 99.7 | 96.4 | 99.6 | 97.4 | 95.0 | 96.2 | 61.2 |
| `wood` | 223 / 79 | 99.5 | 93.3 | 99.8 | 96.7 | 98.3 | 97.5 | 59.1 |
| `zipper` | 216 / 151 | 96.1 | 98.5 | 98.6 | 98.2 | 91.6 | 94.8 | 59.7 |
| **Mean (15)** | 3271 / 1725 | **96.7** | **97.4** | **98.9** | **98.4** | **82.2** | **88.3** | 67 |

Across all 1,725 test images: **1002 defects caught, 256 missed; 452 good parts passed, only 15 false alarms** (overall accuracy 84.3%). Training all 15 models took about 1 minute per category on a laptop CPU.

The full per-category evaluation (thresholds, confusion matrix, detection rate per defect type, score distributions) is in `backend/models/<category>/metrics.json` and on the **Detection Models** page.

**What the numbers mean**
- **Image AUROC:** how well the anomaly score separates good parts from defective ones, regardless of threshold (1.0 is perfect).
- **Pixel AUROC:** how well the heatmap marks the defective pixels, compared against MVTec's ground-truth masks.
- **AP (average precision):** the image-level area under the precision–recall curve. This is the image-level version of the brief's "mAP" metric.
- **F1, precision, recall:** measured at the calibrated threshold.
- **ms/img:** inference time per image on this laptop's CPU at 224 px during evaluation. In the live app, end-to-end time also includes reading the full-size image and drawing the heatmap.

**What the evaluation showed** (each category's report on the Detection Models page has the details)
- The **calibrated threshold is conservative**. Precision is very high (few false alarms), but some subtle defects fall below it. That's why recall and F1 are lower for **capsule, grid, pill and screw** even though their AUROC is high. The "oracle best F1" in each `metrics.json` shows what a threshold tuned on labels would achieve. It's only there for reference, since tuning on test labels would be cheating.
- **Logical defects are hard for any patch-based method.** For example, cable's **`cable_swap`** (cables in the wrong colour order) is detected **0 of 12** times, because every patch looks normal on its own. Catching these needs a global or semantic model, which is planned for Milestone 3's classification work.
- Small, low-contrast defects on **screw** are the hardest. They're also the hardest category in the published PatchCore results.

### End-to-end check in the running app
- Imported 40 real bottle test images and ran inspection from the batch page: **40 of 40 verdicts matched MVTec's ground truth** (31 defective, 9 good).
- The heatmap and boxes line up with the ground-truth defect masks in the image viewer.
- The Inspection Monitor's confusion matrix showed 100% accuracy, precision, recall and F1 for that batch.

---

## 5. New API endpoints

| Method | Endpoint | Role | Purpose |
|---|---|---|---|
| GET | `/api/processing/options` | any | Available denoise and enhancement methods, and the defaults |
| GET | `/api/images/{id}/pipeline` | any | Run the preprocessing pipeline on one image and return every stage plus features before and after |
| GET | `/api/reports/quality` | any | Quality report for all images, a category (`?category=`) or a batch (`?batch_id=`) |
| GET | `/api/reports/quality.csv` | any | The same report as CSV, one row per image |
| GET | `/api/models` | any | Every category's model status and headline metrics |
| GET | `/api/models/{category}` | any | Full evaluation report, including score distributions |
| POST | `/api/models/{category}/train` | admin, engineer | Train a model in the background (one job at a time) |
| POST | `/api/batches/{id}/inspect` | admin, engineer | Run defect detection on a batch in the background (`?rerun=true` to redo it) |
| GET | `/api/images/{id}/heatmap` | any | The transparent heatmap PNG for overlays |
| GET | `/api/dashboard/detection` | any | Monitoring stats: pass/fail, agreement with ground truth, latency, per-day, per-category, score histogram, latest defects |

Changed endpoints:
- Batches now include `inspected_count`, `defect_count` and `inspecting`.
- Images include `prediction` and `features`.
- Camera capture takes `auto_inspect` (default `true`).

---

## 6. Frontend

| Page | What it does |
|---|---|
| **Inspection Monitor** (new) | KPI cards (inspected, defects, pass rate, latency) and a chart of daily throughput with the defect rate. Also a **live confusion matrix against ground truth**, a histogram of anomaly scores with the threshold, defect rate per product, and a gallery of the latest defects with heatmaps. Refreshes every 5 s. |
| **Detection Models** (new) | A card for each of the 15 categories with AUROC, F1 and recall, plus a **Train** button with live progress. Clicking a card opens the full report: 8 metrics, a **score distribution of good vs defective parts with the threshold line**, a **confusion matrix**, and the **detection rate for each defect type**. |
| **Processing Lab** (new) | Pick any stored image, choose denoising, enhancement, CLAHE clip limit, gamma and sharpening, and step through each stage next to the original. There's also a feature table with before/after/change and histograms. |
| **Quality Reports** (new) | Choose all images, a product or a batch. Shows KPIs, recommendations, 8 metric histograms with p5/mean/p95, a per-category table and outliers (each linking to its image), with CSV export and print. |
| **Batch view** | A **Run / Re-run inspection** button with a live progress bar, a PASS/DEFECT chip and score on each image, boxes over defects, and a filter by verdict. In the viewer: a **heatmap overlay** (toggle with **H**), labelled boxes, a **score gauge**, the region list, whether the result agrees with ground truth, and a link to the Processing Lab. |
| **Line Camera** | Frames are **inspected automatically as they're captured**. The live view shows the heatmap, boxes and a **REJECT/PASS** stamp, and the filmstrip labels each frame. |
| **Landing page** | Image processing and defect detection are now marked **live**. |

---

## 7. Tests

There are now **33 pytest tests, and all pass**. The 12 new ones (in `tests/test_milestone2.py`) cover:
- **Preprocessing:** the order of pipeline stages, rejecting an invalid config, **denoising measurably lowers the noise estimate**, and feature keys, including a check that the histogram sums to 1
- **Metrics:** AUROC (perfect, inverted and tied scores, plus the single-class case), average precision, and the confusion matrix
- **Detection end to end:** training writes the model and every metric, the `/models` endpoints work, batch inspection produces predictions, heatmap PNGs and ground-truth stats, inspection without a model returns 409, and the background inspection endpoint finishes
- **Processing API and reports:** pipeline stages come back as data URIs, a bad option returns 422, and the quality report and CSV have the right row count

The tests use a backbone with random weights (`BACKBONE_PRETRAINED=false`) and the synthetic dataset, so they run offline in about 40 s. The real ImageNet results are the ones in section 4.

---

## 8. New and changed files

```
backend/app/ml/__init__.py
backend/app/ml/patchcore.py          PatchCore: feature extractor, coreset, scoring, calibration, localisation
backend/app/ml/metrics.py            AUROC, average precision, classification report, using NumPy only
backend/app/ml/service.py            training + evaluation, model registry/cache, background training
backend/app/services/preprocessing.py
backend/app/services/inspection.py   prediction engine + background batch worker
backend/app/services/reports.py      quality report + CSV
backend/app/routers/detection.py     models, train, inspect, heatmap, monitoring stats
backend/app/routers/processing.py    pipeline preview, quality report endpoints
backend/scripts/train_detector.py    command-line training for one, several or all categories
backend/models/<category>/metrics.json   evaluation results for all 15 categories (model.pt is git-ignored)
backend/models/summary.json
backend/tests/test_milestone2.py
backend/app/models.py                + DefectPrediction table, InspectionImage.features
backend/app/db.py                    + add_missing_columns() forward migration
backend/app/schemas.py, core/config.py, main.py, routers/batches.py, dataset.py, dashboard.py, services/ingest.py
backend/requirements.txt             + torch 2.14.1, torchvision 0.29.1 (CPU)
frontend/src/pages/Monitor.jsx, Models.jsx, ProcessingLab.jsx, Reports.jsx   (new)
frontend/src/pages/BatchDetail.jsx, Camera.jsx, Dashboard.jsx, Landing.jsx  (updated)
frontend/src/components/ui.jsx       + VerdictBadge, ScoreGauge
frontend/src/components/AppShell.jsx, App.jsx, api.js
docs/architecture.md, README.md
```

---

## 9. How to reproduce

```bash
cd backend
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python scripts/train_detector.py          # about 1 min per category on CPU; writes models/*
pytest                                    # 33 tests
uvicorn app.main:app --port 8000
```

Then open the app, go to **MVTec Dataset**, import a category, open the batch and click **Run inspection**.

---

## 10. Next: Milestone 3 (Weeks 5 & 6)

- **Defect type classification:** a supervised classifier over the detected regions, trained with MVTec's defect-type folders. It should also help with the logical defects described above.
- **Severity scoring:** size × 30% + location × 25% + type × 25% + confidence × 20%, with Low / Medium / High / Critical levels and send-for-manual-review when confidence is below 70%.
- **Quality control decisions:** pass/fail rules, inspection reports and recommendations.
- **Defect analytics:** trend monitoring over time.
