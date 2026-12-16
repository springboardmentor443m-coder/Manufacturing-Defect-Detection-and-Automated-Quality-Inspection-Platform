# VisionInspect-AI

An AI-powered industrial visual inspection system that detects potential product defects using deep learning and reconstruction-based anomaly detection.

## Project Overview

VisionInspect-AI uses a Convolutional Autoencoder trained exclusively on normal bottle images from the MVTec Anomaly Detection (MVTec AD) dataset. It identifies potential defects by measuring reconstruction errors and produces anomaly heatmaps to highlight suspicious regions.

The trained model is integrated with a FastAPI backend and a React frontend, allowing users to upload product images and view inspection results.

**Current scope:** Bottle category of MVTec AD.

## Features

- Train a Convolutional Autoencoder using normal product images.
- Detect potential anomalies using reconstruction error.
- Generate anomaly heatmaps for visual inspection.
- Provide image-level predictions and anomaly scores.
- Expose predictions through a FastAPI REST API.
- Upload images and view results through a React dashboard.
- Display inspection history and saved thresholds.

## Technologies

- Python, PyTorch, Torchvision
- NumPy, OpenCV, Pillow
- Scikit-learn, Matplotlib
- FastAPI, Uvicorn
- React, Vite, JavaScript
- HTML, CSS

## Model Architecture

The system uses a Convolutional Autoencoder:

1. Input images are resized to 128x128 pixels.
2. The encoder compresses image features into a compact representation.
3. The decoder reconstructs the input image.
4. Reconstruction error is calculated between the input and reconstructed images.
5. Higher errors indicate potentially anomalous regions.

The model is trained using normal bottle images only.

## Dataset

MVTec Anomaly Detection (MVTec AD), Bottle category:

- Normal training images: 209
- Training split: 167 images
- Validation split: 42 images
- Test images: 83
- Normal test images: 20
- Defective test images: 63

The dataset is not included in this repository. Refer to `data/README.md` for setup instructions.

## Evaluation Results

Image-level evaluation on all 83 bottle test images:

| Metric | Score |
|---|---:|
| Precision | 97.56% |
| Recall | 63.49% |
| F1-score | 76.92% |
| AUROC | 87.38% |

Pixel-level evaluation on all test images:

| Metric | Score |
|---|---:|
| Precision | 21.48% |
| Recall | 24.68% |
| F1-score | 22.97% |
| AUROC | 79.17% |

The model identifies many defective images with high precision, but its recall and pixel-level localization leave room for improvement. Heatmaps should be interpreted as visual indicators of reconstruction error, not definitive defect segmentation masks.

Detailed metrics and comparison images are available in `results/bottle/`.

## Project Structure

```text
VisionInspect-AI/
├── ML/
├── training/
├── evaluation/
├── models/
├── results/
├── backend/
├── frontend/
├── data/
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

### 1. Clone the repository

```bash
git clone https://github.com/rashmi-mallarapu/VisionInspect-AI.git
cd VisionInspect-AI
```

### 2. Create and activate a Python environment

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Python dependencies

```powershell
pip install -r requirements.txt
```

### 4. Configure the dataset

Follow `data/README.md` and create `data/DATASET_LOCATION.txt` with the path to your local MVTec AD dataset.

### 5. Start the backend

```powershell
python -m uvicorn backend.main:app --reload
```

Backend: `http://127.0.0.1:8000`

API documentation: `http://127.0.0.1:8000/docs`

### 6. Start the frontend

Open a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Frontend: `http://localhost:5173`

## Training and Evaluation

Train the bottle autoencoder:

```powershell
python training/train_bottle.py
```

Evaluate the trained model:

```powershell
python evaluation/evaluate_bottle.py
```

## Development Status

- [x] Dataset audit and preparation
- [x] Bottle autoencoder implementation
- [x] Model training and checkpoint creation
- [x] Image-level and pixel-level evaluation
- [x] Anomaly heatmap generation
- [x] FastAPI backend integration
- [x] React inspection dashboard
- [x] Frontend-backend integration
- [ ] Improve defect localization and recall
- [ ] Extend evaluation to additional MVTec categories

## Future Improvements

- Improve anomaly scoring and defect localization.
- Experiment with alternative anomaly detection architectures.
- Evaluate additional MVTec AD categories.
- Improve model generalization and recall.

## Project

**VisionInspect-AI — Deep Learning-Based Industrial Visual Anomaly Detection**