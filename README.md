# VisionAI – Industrial Defect Inspection and Automated Quality Inspection Platform

## Project Overview

VisionAI is an AI-powered industrial defect inspection platform designed to automate product quality inspection using deep learning and computer vision.

The system analyzes industrial product images, identifies potential defects, generates visual anomaly maps, and provides inspection decisions through an interactive web dashboard.

The platform combines multiple segmentation models and an anomaly detection model to support automated quality assessment.

## Key Features

- Automated industrial defect detection and inspection.
- Deep learning-based semantic segmentation.
- PatchCore-based anomaly detection.
- Ensemble-based inspection and calibrated decision thresholds.
- Defect localization and heatmap visualization.
- Interactive web-based inspection dashboard.
- Inspection result reporting with PDF export.
- Backend API for image inspection.
- Support for Cable, Capsule, and Hazelnut product categories.

## AI Models Implemented

The project integrates five deep learning architectures:

| Model | Purpose |
|---|---|
| U-Net with ResNet34 | Semantic segmentation |
| DeepLabV3+ with ResNet50 | Semantic segmentation |
| DeepLabV3+ with ResNet101 | Semantic segmentation |
| SegFormer-B2 | Transformer-based segmentation |
| PatchCore with ResNet18 | Anomaly detection |

The trained model checkpoints and PatchCore memory banks are maintained in the `checkpoints/` directory using Git Large File Storage (Git LFS).

## Project Structure

```text
Vision_Inspect_Final/
│
├── api/
│   └── main.py
│
├── checkpoints/
│   ├── unet_resnet34/
│   ├── deeplabv3plus_resnet50/
│   ├── deeplabv3plus_resnet101/
│   ├── segformer_b2/
│   └── patchcore_resnet18/
│
├── configs/
│   └── ensemble_calibration.json
│
├── frontend/
│   ├── src/
│   ├── public/
│   ├── package.json
│   └── vite.config.js
│
├── notebooks/
│   └── Industrial_Defect_Inspection.ipynb
│
├── results/
│   └── segmentation_training_progress.csv
│
├── src/
│   ├── inference/
│   └── models/
│
├── .gitattributes
└── .gitignore
```

## Technologies Used

**Artificial Intelligence and Backend**
- Python
- PyTorch
- Computer Vision
- Semantic Segmentation
- Anomaly Detection
- FastAPI
- Uvicorn

**Frontend**
- React
- JavaScript
- Vite
- CSS

**Version Control and Storage**
- Git
- GitHub
- Git LFS

## Installation and Setup

### 1. Clone the repository

```bash
git clone -b dhivakar https://github.com/springboardmentor443m-coder/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform.git
cd Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform
```

### 2. Install Git LFS and download model files

Install Git LFS from https://git-lfs.com/ if it is not already installed.

Then run:

```bash
git lfs install
git lfs pull
```

This downloads the actual trained model files.

### 3. Set up the Python environment

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows CMD:

```cmd
.venv\Scripts\activate
```

Install the Python dependencies required by the project.

Use the dependency list or installation instructions maintained with the project.

### 4. Start the backend

From the project root:

```bash
python -m uvicorn api.main:app --host 0.0.0.0 --port 8000
```

The backend API will be available at:

```text
http://localhost:8000
```

### 5. Start the frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the application in your browser:

```text
http://localhost:5173/
```

## Inspection Workflow

1. Open the VisionAI web dashboard.
2. Select or upload an industrial product image.
3. Submit the image for inspection.
4. The backend processes the image using the configured AI models.
5. The system evaluates segmentation and anomaly detection outputs.
6. The dashboard displays the inspection decision, anomaly score, and visual heatmap.
7. Generate a PDF inspection report when required.

## Supported Product Categories

- Cable
- Capsule
- Hazelnut

## Model Storage

Large trained model checkpoints are stored using Git LFS to avoid GitHub's regular Git file-size restrictions.

The repository includes:
- Segmentation model checkpoints.
- PatchCore memory banks.
- Ensemble calibration configuration.

The dataset files are excluded from the repository and should be provided separately when required.

## Future Enhancements

- Expand the system to additional industrial product categories.
- Improve defect localization and detection performance.
- Optimize model inference speed.
- Integrate real-time camera-based inspection.
- Extend inspection analytics and reporting.
- Evaluate deployment in industrial production environments.

## Conclusion

VisionAI demonstrates an integrated approach to automated industrial quality inspection using deep learning, computer vision, anomaly detection, and a web-based application.

The platform brings together trained AI models, backend inference services, and an interactive frontend to support intelligent defect inspection and quality assessment.

---

**Project:** VisionAI – Industrial Defect Inspection and Automated Quality Inspection Platform

**Branch:** `dhivakar`
