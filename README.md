# VisionInspect AI
### Manufacturing Defect Detection and Automated Quality Inspection Platform

## Project Overview
VisionInspect AI is a computer vision-based platform designed to identify and segment manufacturing defects in product images.

The project focuses on CNN-based image segmentation to locate defective regions at the pixel level and support automated quality inspection.

## Objectives
- Explore manufacturing defect datasets.
- Perform image preprocessing.
- Develop a CNN-based segmentation model.
- Identify and visualise defective regions.
- Evaluate segmentation performance.
- Develop a foundation for automated quality inspection.

## Technology Stack
- Python
- PyTorch
- Torchvision
- OpenCV
- NumPy
- Matplotlib
- Pillow
- Scikit-learn

## Planned Model
U-Net-based Convolutional Neural Network for image segmentation.

## Project Structure
- `data/` – Dataset storage and preparation
- `notebooks/` – Experiments and analysis
- `src/` – Source implementation
- `models/` – Model definitions and checkpoints
- `results/` – Predictions and evaluation outputs
- `tests/` – Testing

## Environment Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Current Development Status
- Project structure created.
- Python environment configured.
- PyTorch installation verified.
- Dataset selection and exploration pending.
- Segmentation model implementation pending.

## Note
This project is under active development. Model performance and implementation results will be documented after actual experiments.