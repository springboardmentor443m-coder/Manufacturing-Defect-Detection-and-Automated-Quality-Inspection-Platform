# VisionInspect AI — Observations and Recommended Approach

## 1. Project objective

Develop an industrial quality inspection platform that detects anomalies, localizes defects, classifies known defect types, assesses severity, generates quality decisions and provides manufacturing analytics.

## 2. Existing implementation (Baseline V1)

- Dataset: MVTec AD, Cable category.
- Preprocessing: denoising, CLAHE and normalization.
- Backbone: pretrained ResNet50; global 2048-dimensional feature vector.
- Anomaly detection: image-level KNN.
- Threshold: 95th percentile (6.235).
- Resolution: 224 × 224.
- Training subset: 100 images (80 reference, 20 calibration).
- Testing subset: 110 images.
- Execution: CPU.

### Recorded baseline metrics (as reported in the previous review)

| Metric | Value |
|---|---:|
| Accuracy | 64.5% |
| Precision | 80.6% |
| Recall | 67.5% |
| F1-score | 73.5% |
| ROC-AUC | 75.5% |

| Actual / Predicted | Normal | Defective |
|---|---:|---:|
| Normal | 17 | 13 |
| Defective | 26 | 54 |

**Key observation:** 26 of 80 defective images were missed (32.5% false negative rate). An always-defective classifier would achieve 72.7% accuracy on this subset, illustrating why accuracy alone is insufficient.

### Mean anomaly scores by defect type

| Defect | Mean score |
|---|---:|
| Missing cable | 8.74 |
| Combined | 7.78 |
| Bent wire | 7.63 |
| Missing wire | 7.14 |
| Cut outer insulation | 6.58 |
| Cut inner insulation | 6.44 |
| Cable swap | 6.31 |
| Poke insulation | 6.25 |
| Normal | 6.02 |

Several subtle defects are close to the threshold of 6.235. Threshold tuning alone is unlikely to address the underlying feature representation problem.

## 3. Potential causes of poor performance

| Observation | Potential impact |
|---|---|
| Only 100 of 224 available normal training images used | Limited coverage of normal variations |
| Downsampling to 224 × 224 | Small defects may disappear |
| Global feature pooling | Local defect information is lost |
| Denoising | May remove subtle defects |
| CLAHE | May amplify irrelevant texture or lighting |
| Reference bank of 80 images | Limited normal reference coverage |
| Calibration using 20 images | Unstable threshold estimation |
| Image-level KNN | No precise defect localization |
| Partial test dataset | Incomplete evaluation |

These are diagnostic hypotheses, not experimentally established causal effects. Use ablation experiments to verify them.

## 4. Alternative models

| Model | Approach | Localization | Role |
|---|---|---|---|
| ResNet50 + KNN | Global feature distance | No | Existing baseline |
| Autoencoder | Reconstruction | Yes | Secondary baseline |
| PaDiM | Patch-level statistics | Yes | Comparison model |
| PatchCore | Patch-level memory bank | Yes | Recommended starting point |
| EfficientAD | Student-teacher learning | Yes | Real-time alternative |
| FastFlow | Normalizing flows | Yes | Alternative |
| SuperSimpleNet | Synthetic anomaly learning | Yes | Advanced alternative |
| YOLO Segmentation | Supervised detection and segmentation | Yes | Known defect classification |

## 5. Recommended hybrid approach

### Stage 1: PatchCore

Use normal training images to extract intermediate spatial features from a pretrained WideResNet50-2 backbone. Store representative local features in a memory bank using coreset sampling. Compare new image patches against the memory bank to generate image-level anomaly scores and pixel-level anomaly maps.

Unlike global ResNet50 features, patch-level representations retain spatial information and can help identify small defects. PatchCore does not require defective training images for the initial anomaly detection stage.

### Stage 1B: EfficientAD

Benchmark EfficientAD as a faster student-teacher alternative. Select the production model based on measured recall, localization performance, latency and memory requirements rather than assuming either model will win.

### Stage 2: YOLO Segmentation

Use separately collected and annotated defect images to identify known defect categories and generate segmentation masks. Preserve the official anomaly detection test set. If an anomaly cannot be classified reliably, label it Unknown Defect — Manual Review Required.

## 6. Proposed architecture

```mermaid
flowchart TD
    A[Image acquisition] --> B[ROI extraction, normalization and quality checks]
    B --> C[PatchCore anomaly detection]
    C --> D{Anomaly detected?}
    D -->|No| E[Pass candidate subject to quality rules]
    D -->|Yes| F[YOLO segmentation and defect classification]
    F --> G[Severity assessment]
    G --> H[Reject, rework or manual review]
    E --> I[FastAPI and database]
    H --> I
    I --> J[Manufacturing analytics dashboard]
```

A low-confidence or unknown result should be routed to review. The sequential design can miss defects if Stage 1 produces false negatives; validate this risk before deployment.

## 7. Proposed notebook configuration

| Parameter | Baseline | Proposed |
|---|---|---|
| Dataset | MVTec AD Cable | Same category initially |
| Normal images | 100 | All 224 available, with calibration split |
| Test images | 110 | Complete official test set (150) |
| Resolution | 224 × 224 | Compare 256 and 512 |
| Backbone | ResNet50 | WideResNet50-2 |
| Features | Global vector | Intermediate layers 2 and 3 |
| Algorithm | KNN | PatchCore |
| Memory bank | 80 vectors | Representative local patches |
| Coreset | None | Start at 10% |
| Denoising / CLAHE | Enabled | Disabled initially; test via ablation |
| Threshold | Fixed percentile | Independent validation calibration |
| Localization | None | Pixel-level heatmaps |
| Hardware | CPU | Colab GPU if available |
| Framework | Custom PyTorch | Anomalib + PyTorch |

## 8. Evaluation and proposed targets

| Metric | Baseline | Aspirational target |
|---|---:|---:|
| Accuracy | 64.5% | 90%+ |
| Precision | 80.6% | 90%+ |
| Recall | 67.5% | 95%+ |
| F1-score | 73.5% | 92%+ |
| ROC-AUC | 75.5% | 95%+ |

Targets are not measured or guaranteed. Prioritize recall and false negative rate while monitoring false rejects. Also measure image AUROC, pixel AUROC, AUPRO, precision-recall curves, per-defect performance, inference latency and memory usage.

For fair comparisons, rerun the baseline and alternatives on identical splits. Calibrate thresholds independently of the final test set; use separate validation defects if available. Keep the final test set untouched during model selection. Report the limitations of any normal-only calibration.

## 9. Severity scoring improvement

The project PDF proposes size (30%), location (25%), type (25%) and confidence (20%). Model confidence should instead be separated from physical severity: a low-confidence crack is not necessarily less dangerous.

Proposed alternative (all inputs scored 0–100):

`Severity = 0.35 × Size + 0.35 × Location + 0.30 × Type`

| Score | Level | Suggested action |
|---|---|---|
| 80–100 | Critical | Reject or urgent review |
| 60–<80 | High | Repair or rework |
| 40–<60 | Medium | Inspection review |
| 0–<40 | Low | Check acceptance criteria |

Example: size 85, location 90, type 95 gives severity 89.75 (critical). Low confidence should independently trigger manual review; 70% is an illustrative threshold only and requires calibrated confidence. Validate weights, physical measurements, critical zones and acceptance rules with quality experts.

## 10. Implementation roadmap

1. **Stage 1A:** Implement PatchCore with full dataset coverage, heatmaps and evaluation.
2. **Stage 1B:** Compare baseline, PaDiM, PatchCore and EfficientAD on identical evaluation conditions.
3. **Stage 2:** Implement known defect classification and segmentation using separate labelled data.
4. **Stage 3:** Implement severity scoring and pass/reject/rework/review decisions.
5. **Stage 4:** Integrate models with FastAPI and MongoDB or PostgreSQL.
6. **Stage 5:** Build React dashboard with inspection history, heatmaps, defect trends, rejection rates and reports.
7. **Stage 6:** Test robustness, optimize inference, containerize using Docker and deploy.

## 11. Suggested notebook organization

```text
01_Baseline_ResNet50_KNN.ipynb
02_PatchCore_Anomaly_Detection.ipynb
03_EfficientAD_Anomaly_Detection.ipynb
04_Model_Comparison.ipynb
05_Defect_Classification.ipynb
06_Severity_Quality_Control.ipynb
```

Retain the original notebook as Baseline V1 for before-versus-after analysis.

## 12. Resources

- [Anomalib GitHub](https://github.com/open-edge-platform/anomalib)
- [Anomalib documentation](https://anomalib.readthedocs.io/)
- [MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad)
- [PatchCore paper](https://arxiv.org/abs/2106.08265)
- [EfficientAD paper](https://arxiv.org/abs/2303.14535)

## 13. Final recommendation and limitations

Start with **PatchCore + WideResNet50-2 + Anomalib + MVTec AD + GPU**. Do not switch to YOLO alone because the project also needs to detect previously unseen defects and the standard MVTec AD training split contains only normal images.

Immediate deliverable: Stage 1 V2 with dataset loading, preprocessing, anomaly maps, localization, independent threshold calibration, performance evaluation and model export.

This document consolidates the previous assistant review of the project PDF and Stage 1 notebook. Baseline figures are carried forward from that review, not independently reverified here. Proposed models, parameters, thresholds and targets are recommendations, not experimentally validated results. No retraining or benchmarking was performed for this document.
