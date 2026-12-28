# VisionInspect AI
### Manufacturing Defect Detection and Automated Quality Inspection Platform

VisionInspect AI is a deep-learning-based quality inspection platform designed to detect, classify, and localize manufacturing defects in industrial products.

The system combines three AI model components — **PatchCore, ResNet18, and U-Net** — to provide automated visual inspection across four MVTec AD product categories.

## 1. Project Overview

Manual quality inspection can be time-consuming and may lead to inconsistent defect identification. VisionInspect AI aims to support automated inspection by analyzing product images and identifying potential manufacturing defects.

### Objectives
- Detect defective and normal products.
- Identify the specific type of manufacturing defect.
- Localize suspicious regions in product images.
- Generate pixel-level defect segmentation masks.
- Provide inspection results through an interactive web dashboard.

## 2. Supported Product Categories

The system supports four product categories from the MVTec Anomaly Detection dataset:

| Product | Defect Categories |
|---|---|
| Bottle | Broken Large, Broken Small, Contamination |
| Cable | Bent Wire, Cable Swap, Combined, Cut Insulation, Missing Cable, Missing Wire, Poke Insulation |
| Hazelnut | Crack, Cut, Hole, Print |
| Metal Nut | Bent, Color, Flip, Scratch |

## 3. AI Models and Architecture

VisionInspect AI uses three main model components.

### 1. PatchCore – Anomaly Detection
- Uses a pretrained ResNet18 feature extractor.
- Learns normal product feature representations.
- Uses product-specific memory banks and anomaly thresholds.
- Determines whether an uploaded product is Normal or Defective.
- Generates anomaly heatmaps for suspicious regions.

### 2. ResNet18 – Defect Classification
- Fine-tuned ResNet18 classification model.
- Trained to recognize 23 classes across four product categories.
- Identifies the predicted defect category.
- Provides classification confidence.

### 3. U-Net – Defect Segmentation
- Independently trained U-Net segmentation architecture.
- Generates binary defect masks.
- White pixels represent predicted defect regions.
- Black pixels represent background or non-defective regions.

### Shared Model Architecture

The system uses shared models across all four product categories. PatchCore uses separate product-specific memory banks and thresholds, while the defect classifier and U-Net are shared across the supported categories.

## 4. System Workflow

1. User selects a product category.
2. User uploads a product image.
3. PatchCore performs anomaly detection.
4. The system determines whether the product is Normal or Defective.
5. ResNet18 predicts the defect category when a defect is detected.
6. U-Net generates the segmentation mask.
7. The dashboard displays the inspection results and visualizations.

## 5. Key Features

- Multi-product defect inspection.
- Normal and defective product classification.
- Defect type identification.
- Anomaly heatmap visualization.
- Defect localization overlay.
- Binary defect segmentation.
- Classification confidence display.
- Defect pixel area calculation.
- Interactive web-based dashboard.
- Dedicated project information page.

## 6. Technology Stack

| Component | Technologies |
|---|---|
| Programming Language | Python, JavaScript |
| Deep Learning | PyTorch, Torchvision |
| Computer Vision | OpenCV, Pillow |
| Machine Learning | Scikit-learn |
| Backend | FastAPI |
| Frontend | HTML, CSS, JavaScript |
| Dataset | MVTec AD |
| Development Environment | VS Code |

## 7. Experimental Results

### PatchCore – Image-Level Evaluation

| Product | Accuracy | AUROC |
|---|---:|---:|
| Bottle | 98.80% | 99.92% |
| Cable | 88.00% | 95.75% |
| Hazelnut | 95.45% | 99.68% |
| Metal Nut | 92.17% | 98.83% |

### U-Net – Segmentation Evaluation

| Product | Mean Defect Dice | Mean Defect IoU |
|---|---:|---:|
| Bottle | 70.97% | 58.55% |
| Cable | 54.97% | 44.82% |
| Hazelnut | 78.35% | 65.25% |
| Metal Nut | 66.77% | 55.94% |

### ResNet18 – Defect Classification

| Metric | Result |
|---|---:|
| Validation Accuracy | 83.70% |
| Macro F1-score | 78.27% |

**Evaluation Note:** These are experimental results from the project's current evaluation setup. The classification training and validation samples were split from labelled MVTec test images, so these results should not be interpreted as an independent benchmark or production-level performance guarantee.

## 8. Project Structure

```text
VisionInspect-AI/
│
├── backend/
│   ├── main.py
│   ├── model_loader.py
│   ├── predictor.py
│   │
│   ├── ml/
│   │   ├── unet_model.py
│   │   ├── train_unet.py
│   │   ├── evaluate_unet.py
│   │   ├── defect_classifier.py
│   │   ├── train_defect_classifier.py
│   │   └── train_defect_classifier_finetune.py
│   │
│   └── models/
│       ├── unet_best.pth
│       ├── defect_classifier_finetuned_best.pth
│       └── dataset/
│
├── frontend/
│   ├── index.html
│   ├── about.html
│   ├── style.css
│   └── script.js
│
├── visioninspect_final/
│   ├── resnet_feature_extractor.pth
│   ├── bottle/
│   ├── cable/
│   ├── hazelnut/
│   └── metal_nut/
│
└── README.md
```

*The structure above highlights the main project files; additional evaluation scripts and model artifacts may also be present.*

## 9. Installation and Execution

### Prerequisites
- Python 3.10 or compatible version.
- Git.
- VS Code.
- Required Python packages.
- Trained model checkpoints.
- MVTec AD dataset.

### Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd VisionInspect-AI
```

### Create a Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### Install Dependencies

If a `requirements.txt` file is included:

```bash
pip install -r requirements.txt
```

### Start the Backend

From the project root:

```bash
uvicorn backend.main:app --reload
```

Backend API:

`http://127.0.0.1:8000`

API documentation:

`http://127.0.0.1:8000/docs`

### Start the Frontend

Open `frontend/index.html` using VS Code Live Server or another local static web server.

Ensure the frontend API URL matches the running backend:

```javascript
const API_URL = "http://127.0.0.1:8000";
```

## 10. Limitations

- Inspection currently supports four selected product categories.
- Product category selection is manual.
- Classification performance varies across defect classes.
- Segmentation quality varies depending on the defect type and shape.
- Classification confidence is a softmax score and is not a calibrated probability.
- Further testing on independent industrial datasets is required before real-world deployment.

## 11. Future Enhancements

- Automatic product category identification.
- Improved defect localization and segmentation.
- Expanded product category support.
- Evaluation on additional real-world manufacturing images.
- Deployment as a production-ready quality inspection service.

## 12. Project Information

**Project:** VisionInspect AI – Manufacturing Defect Detection and Automated Quality Inspection Platform

**Internship:** Infosys Springboard

**Domain:** Artificial Intelligence, Deep Learning and Computer Vision

---

*VisionInspect AI aims to make manufacturing quality inspection more intelligent, consistent, and efficient through deep learning and computer vision.*