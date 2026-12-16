# VisionInspect AI

A local research prototype for visual defect detection on MVTec AD. This repository follows the requested architecture:
`notebooks/`, `src/data/`, `src/models/`, `src/evaluation/`, `src/inference/`, `configs/`, `reports/`, `backend/`, and `frontend/`.

## 1. Setup (Windows PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

In VS Code, install the Microsoft **Python** and **Jupyter** extensions. Select `.venv` as the notebook kernel.

## 2. Dataset

Download MVTec AD from the official MVTec dataset page:
https://www.mvtec.com/research-teaching/datasets/mvtec-ad

Extract it so that the folder structure looks like:

```text
data/
└── mvtec_anomaly_detection/
    └── bottle/
        ├── train/good/
        ├── test/good/
        ├── test/broken_large/
        └── ground_truth/broken_large/
```

Set `DATA_ROOT` in `configs/config.yaml` to `data/mvtec_anomaly_detection`.
The dataset has its own license (CC BY-NC-SA 4.0); review it and do not use the data commercially without permission. Do not upload the dataset to GitHub.

## 3. Run notebooks in order

1. `01_dataset_exploration.ipynb`
2. `02_manifest_and_splits.ipynb`
3. `03_unet_training.ipynb`
4. `04_patchcore_training.ipynb`
5. `05_model_evaluation.ipynb`
6. `06_optional_classifier.ipynb` (optional; scaffold only)

Run from the repository root so `src` imports resolve. Start Jupyter with `python -m jupyter lab`.

## 4. Important experimental note

MVTec AD's official training split contains normal images only. A supervised U-Net needs defect masks, so this project creates a **custom supervised split** by partitioning the official test defect images into train/validation/test subsets. This is not the official MVTec benchmark protocol. The held-out custom test partition is not used for training or threshold selection. Both model paths evaluate on the same held-out manifest.

The memory-bank nearest-neighbour model in this starter project is a transparent **PatchCore-style baseline** using pretrained ResNet18 patch features and a sampled memory bank. It is not a drop-in reproduction of the Anomalib implementation. For formal benchmarking, replace it with a pinned Anomalib PatchCore version and document that version.

## 5. Outputs

- `artifacts/unet_best.pt`: best U-Net weights
- `artifacts/patchcore_memory.npz`: patch-feature memory bank
- `reports/`: metrics and example visualizations

This is a research prototype, not a certified safety-critical inspection system. QC thresholds are configurable starting points and must be calibrated on representative production data.
