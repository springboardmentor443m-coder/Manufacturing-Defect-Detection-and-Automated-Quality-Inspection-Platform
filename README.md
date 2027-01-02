# Manufacturing Defect Detection and Automated Quality Inspection Platform

## VisionAI

An AI-powered manufacturing quality inspection platform that uses deep learning and computer vision to identify, classify, localize, and detect defects in manufactured products.

The project focuses on automating visual quality inspection using three complementary AI approaches: image classification, defect segmentation, and anomaly detection.

---

## 1. Project Overview

Traditional manufacturing quality inspection often depends on manual visual examination. This process can be time-consuming and may produce inconsistent inspection results.

VisionAI aims to improve this process by integrating multiple computer vision models into a unified inspection workflow.

The platform supports three product categories:

- Cable
- Capsule
- Hazelnut

The system uses three AI models to analyze the same uploaded image and combine their findings into a unified inspection result.

## 2. Project Objectives

- Automate visual defect inspection.
- Classify products as good or defective.
- Identify and localize defective regions.
- Detect abnormal patterns using anomaly detection.
- Compare different deep learning architectures.
- Integrate trained AI models into a REST API backend.
- Develop a unified inspection result using multiple model outputs.
- Provide an accessible frontend for image-based quality inspection.

## 3. AI Models Implemented

### A. Image Classification – ResNet18

**Objective:** Classify an uploaded product image as GOOD or DEFECTIVE.

Models evaluated:

- Custom CNN
- ResNet18

ResNet18 was selected because it achieved better defective-class F1-scores across the three evaluated categories.

| Category | Accuracy | Defective Precision | Defective Recall | Defective F1 |
|---|---:|---:|---:|---:|
| Cable | 96.49% | 100% | 85.71% | 92.31% |
| Capsule | 84.91% | 76.47% | 76.47% | 76.47% |
| Hazelnut | 98.68% | 100% | 90.91% | 95.24% |

Average defective-class F1-score:

- ResNet18: 88.01%
- Custom CNN: 53.25%

**Selected model:** ResNet18.

### B. Defect Segmentation – SegFormer-B2

**Objective:** Identify and localize defective pixels in an uploaded image.

Architectures evaluated:

1. U-Net ResNet34
2. DeepLabV3+ ResNet50
3. DeepLabV3+ ResNet101
4. SegFormer-B2

Evaluation metrics:

- Dice coefficient
- Intersection over Union (IoU)
- Precision
- Recall

Dice comparison:

| Model | Cable | Capsule | Hazelnut | Average |
|---|---:|---:|---:|---:|
| U-Net ResNet34 | 0.0609 | 0.0265 | 0.4267 | 0.1714 |
| DeepLabV3+ ResNet50 | 0.0980 | 0.0222 | 0.4931 | 0.2044 |
| DeepLabV3+ ResNet101 | 0.0242 | 0.0029 | 0.3492 | 0.1254 |
| SegFormer-B2 | 0.0554 | 0.0657 | 0.6387 | 0.2533 |

**Selected model:** SegFormer-B2, based on its highest average Dice coefficient among the evaluated architectures.

The segmentation model produces a probability map and a binary defect mask.

### C. Anomaly Detection – PatchCore ResNet18

**Objective:** Identify abnormal product patterns by comparing extracted image features against a memory bank of normal product features.

Implementation:

- ResNet18 feature extractor.
- Frozen feature extraction layers.
- Normal feature memory bank.
- Nearest-neighbour distance calculation.
- Anomaly map generation.
- Anomaly score calculation using the average of the highest 1% anomaly-map values.

Evaluation results:

| Category | ROC-AUC | Average Precision | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| Cable | 0.9861 | 0.9919 | 1.0000 | 0.8152 | 0.8982 |
| Capsule | 0.8783 | 0.9693 | 0.9697 | 0.5872 | 0.7314 |
| Hazelnut | 0.9986 | 0.9992 | 1.0000 | 0.7857 | 0.8800 |

**Selected model:** PatchCore ResNet18.

Note: PatchCore anomaly scores are distance-based measurements, not probabilities.

---

## 4. Combined AI Inspection System

The project has evolved from selecting and using individual AI models to developing a combined multi-model inspection approach.

All three selected models analyze the same uploaded product image.

### Combined Inspection Workflow

1. User uploads a product image.
2. User selects the product category.
3. ResNet18 performs image classification.
4. SegFormer-B2 identifies potential defective regions.
5. PatchCore ResNet18 detects anomalous patterns.
6. The decision engine combines the three model outputs.
7. The system generates one unified inspection report.

### Final Inspection Output

The combined inspection system is designed to provide:

- Final inspection status.
- Overall inspection score (0–100%).
- Classification confidence.
- Defect pixel percentage.
- PatchCore anomaly score.
- Supporting inspection information.

Possible final statuses:

- GOOD
- DEFECTIVE
- REVIEW REQUIRED

The combined scoring mechanism must account for the different meanings and scales of the three model outputs. Classification confidence, segmentation measurements, and anomaly distances should not be directly averaged.

Thresholds and scoring rules should be calibrated using validation data and documented before the final score is treated as a validated inspection measure.

---

## 5. Technology Stack

**Programming Language**
- Python

**Deep Learning and Computer Vision**
- PyTorch
- Torchvision
- Transformers
- Segmentation Models PyTorch
- NumPy
- Pillow

**Backend**
- FastAPI
- Uvicorn
- REST API

**Development Environment**
- Visual Studio Code
- Jupyter Notebook
- Git
- GitHub

**Hardware**
- NVIDIA GeForce RTX 2050 GPU (used for model development where supported).

---

## 6. Backend API

The backend is developed using FastAPI.

Individual prediction endpoints:

| Endpoint | Purpose |
|---|---|
| `/predict/classification` | ResNet18 classification |
| `/predict/segmentation` | SegFormer-B2 segmentation |
| `/predict/patchcore` | PatchCore anomaly detection |

The combined inspection workflow is designed to provide a single endpoint for processing all three models and returning a unified result.

API documentation is available through FastAPI Swagger UI at:

`http://127.0.0.1:8000/docs`

---

## 7. Project Structure

The project contains the following major components:

- `src/models/` – Model architectures.
- `src/backend/` – Backend API and prediction logic.
- `checkpoints/` – Trained model checkpoints.
- Model development notebooks – Training, evaluation, and comparison experiments.
- Frontend – User interface for image-based inspection.

---

## 8. Key Project Contributions

- Evaluated multiple architectures for classification.
- Compared four segmentation architectures.
- Implemented PatchCore-based anomaly detection.
- Evaluated models using appropriate classification, segmentation, and anomaly detection metrics.
- Selected models based on comparative evaluation.
- Developed a FastAPI backend for model inference.
- Worked towards integrating multiple AI models into a unified inspection workflow.

---

## 9. Future Improvements

- Improve segmentation performance for cable and capsule categories.
- Calibrate the combined inspection score using validation data.
- Improve handling of disagreements between models.
- Optimize inference speed.
- Improve defect visualization.
- Expand the system to support additional manufacturing product categories.
- Evaluate the complete inspection pipeline on an independent test dataset.

---

## 10. Conclusion

VisionAI demonstrates a multi-model approach to automated manufacturing quality inspection.

By combining classification, segmentation, and anomaly detection, the project aims to provide a more comprehensive understanding of product quality than relying on a single inspection model.

The overall goal is to develop an integrated AI-based quality inspection platform that supports automated, consistent, and explainable defect analysis.
