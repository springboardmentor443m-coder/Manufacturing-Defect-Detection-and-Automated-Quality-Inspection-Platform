# VisionInspect AI — Google Colab Bottle U-Net Training Guide

This guide walks you step-by-step through running the **Bottle** supervised U-Net full fine-tuning baseline on a **Google Colab GPU** runtime.

---

## 1. Where to Find the Generated ZIP Bundle

On your local workstation inside the repository root:

```text
colab_bundle/visioninspect_unet_colab.zip
```

*(If you ever need to regenerate it, run `python scripts/prepare_colab_bottle_bundle.py` from the repository root.)*

This portable ZIP contains **only** the files needed for Bottle training and validation:
- `src/models/unet/`, `src/preprocessing/`, `src/dataset/`
- Protocol B `train_manifest.json` and `val_manifest.json`
- Bottle training (`204`) and validation (`43`) images + binary ground-truth masks (`53`)
- Verified ResNet18 checkpoint (`checkpoints/resnet18-f37072fd.pth`)
- `bundle_manifest.json` (SHA-256 checksums) and `requirements_colab.txt`

> **Protocol Safety:** No `test_manifest.json`, no test images, no Metal Nut/Tile images, no PatchCore files, and no secrets or `.env` files are included.

---

## 2. Upload the Bundle to Google Drive

1. Open [Google Drive](https://drive.google.com).
2. In **My Drive**, create the folder path:
   `VisionInspect_AI/bundles/`
3. Upload `visioninspect_unet_colab.zip` into `My Drive/VisionInspect_AI/bundles/`.
4. Wait until the upload finishes completely before opening Colab.

---

## 3. Open the Training Notebook in Google Colab

1. Upload `notebooks/unet/colab_bottle_training.ipynb` to Google Drive (e.g., `My Drive/VisionInspect_AI/notebooks/`), **or** open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** and select `notebooks/unet/colab_bottle_training.ipynb`.

---

## 4. Enable the GPU Runtime (Mandatory)

1. In the Colab top menu, click **Runtime → Change runtime type**.
2. Set **Hardware accelerator** to **GPU** (e.g., **T4 GPU**).
3. Click **Save**.

> **Important:** The notebook intentionally aborts with an error if CUDA GPU is unavailable. It will never silently fall back to slow CPU training.

---

## 5. Mount Google Drive

1. Run **Section A — Google Drive Setup**.
2. Approve the Google Drive authorization popup when prompted.
3. Confirm the printed output shows `Bundle ZIP path: ... (exists=True)`.

---

## 6. Run Setup, Integrity Verification, and Preflight Checks

Run Sections **B** through **F** in sequence:
- **Section B:** Extracts the ZIP into `/content/visioninspect_colab_work` and verifies every file's SHA-256 checksum plus the ResNet18 checkpoint hash (`f37072fd...`).
- **Section C:** Confirms CUDA GPU availability and runs a fast GPU tensor smoke test.
- **Section D:** Checks package versions without overwriting Colab's CUDA PyTorch build.
- **Section E:** Verifies `UNetCategoryDataModule(category="bottle")` (`204` train / `43` val), split disjointness, and a 1-batch CUDA forward/loss/backward smoke test.
- **Section F:** Initializes `ResNet18UNet` (`freeze_encoder=False`) and `TrainingConfig` (`40` max epochs, patience `10`, `batch_size=8`, `AdamW` `1e-4 / 3e-4`).

---

## 7. Manually Start Bottle Training

1. Only after Sections **A–F** succeed cleanly, run **Section G — Training Cell**.
2. Training calls `UNetTrainer.fit()` and logs train/val losses and validation segmentation metrics after each epoch.
3. Then run **Section H** (validation-only threshold sweep & determinism check) and **Section I** (plots & Drive backup).

---

## 8. Where Checkpoints and Reports Are Saved

Section I copies all outputs to persistent Google Drive storage:

```text
My Drive/VisionInspect_AI/experiments/unet/bottle/
├── unet_bottle.pt                # Best validation checkpoint
├── training_history.json         # Per-epoch loss & metric log
├── experiment_config.json        # Full model/training config & manifest hashes
├── validation_metrics.json       # Full validation report at selected threshold
├── threshold_sweep.json          # Complete validation probability threshold sweep
├── environment_details.json      # Colab GPU & Python/PyTorch versions
├── loss_and_metrics_curves.png   # Loss & validation Dice/IoU curves
├── threshold_sweep_curve.png     # Threshold sweep curve
└── artifact_sha256_manifest.json # SHA-256 checksums for all saved outputs
```

Download `unet_bottle.pt` and the reports back to your local `artifacts/models/unet/bottle/` and `artifacts/reports/unet/bottle/` directories after training completes.

---

## 9. Troubleshooting (No GPU or CUDA Out-Of-Memory)

- **`CUDA GPU is NOT available!` in Section C:**
  - Open **Runtime → Change runtime type → GPU**, save, and run **Runtime → Restart session**, then run Sections **A–F** again.
  - On free Colab tiers, GPUs may be temporarily rate-limited; retry later or switch Google accounts.
- **`CUDA OutOfMemoryError` in Section G:**
  - Do **not** continue with partial state. Click **Runtime → Restart session**.
  - Check which GPU was assigned in Section C (`total_memory`). Standard Colab T4 (`15–16 GB`) comfortably fits `batch_size=8` (`< 2 GB` VRAM). If you encounter an OOM due to shared/smaller VRAM, update `COLAB_BATCH_SIZE = 4` explicitly in **Section E** and document that change before re-running **E → I**.
