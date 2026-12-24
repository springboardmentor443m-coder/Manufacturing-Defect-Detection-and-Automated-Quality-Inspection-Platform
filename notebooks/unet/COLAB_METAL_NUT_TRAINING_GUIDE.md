# VisionInspect AI — Google Colab Metal Nut U-Net Training Guide

This guide walks you step-by-step through running the **Metal Nut** (`metal_nut`) supervised U-Net full fine-tuning baseline on a **Google Colab GPU** runtime.

---

## 1. Where to Find the Generated ZIP Bundle

On your local workstation inside the repository root:

```text
colab_bundle/visioninspect_unet_metal_nut_colab.zip
```

*(If you ever need to regenerate it, run `python scripts/prepare_colab_metal_nut_bundle.py` from the repository root.)*

This portable ZIP contains **only** the files needed for **Metal Nut** training and validation:
- `src/models/unet/`, `src/preprocessing/`, `src/dataset/`
- Derived `metal_nut`-only Protocol B `train_manifest.json` (`234` records) and `val_manifest.json` (`49` records), preserving original source SHA-256 provenance
- Metal Nut training (`234`) and validation (`49`) images + binary ground-truth masks (`65 + 13 = 78`)
- Verified ResNet18 checkpoint (`checkpoints/resnet18-f37072fd.pth`)
- `bundle_manifest.json` (SHA-256 checksums) and `requirements_colab.txt`

> **Protocol & Category Isolation:** No `test_manifest.json`, no test images/masks, no Bottle or Tile files, no PatchCore files, and no secrets or `.env` files are included.

---

## 2. Upload the Bundle to Google Drive

1. Open [Google Drive](https://drive.google.com).
2. In **My Drive**, create the folder path:
   `VisionInspect_AI/bundles/`
3. Upload `visioninspect_unet_metal_nut_colab.zip` into `My Drive/VisionInspect_AI/bundles/`.
4. Wait until the upload finishes completely before opening Colab.

---

## 3. Open the Training Notebook in Google Colab

1. Upload `notebooks/unet/colab_metal_nut_training.ipynb` to Google Drive (e.g., `My Drive/VisionInspect_AI/notebooks/`), **or** open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** and select `notebooks/unet/colab_metal_nut_training.ipynb`.

---

## 4. Enable the GPU Runtime (Mandatory)

1. In the Colab top menu, click **Runtime → Change runtime type**.
2. Set **Hardware accelerator** to **GPU** (e.g., **T4 GPU**).
3. Click **Save**.

> **Important:** The notebook intentionally aborts with an error if CUDA GPU is unavailable. It will never silently fall back to CPU training.

---

## 5. Mount Google Drive

1. Run **Section A — Google Drive Setup**.
2. Approve the Google Drive authorization popup when prompted.
3. Confirm the printed output shows `Bundle ZIP path: ... (exists=True)`.

---

## 6. Run Setup, Integrity Verification, and GPU Preflight Checks

Run Sections **B** through **F** in sequence:
- **Section B:** Extracts the ZIP into `/content/visioninspect_metal_nut_work`, verifies every file's byte size and SHA-256 checksum, verifies derived manifest provenance, checks `resnet18-f37072fd.pth` (`f37072fd...`), and confirms `test_manifest.json` is absent.
- **Section C:** Verifies CUDA GPU availability and runs a GPU tensor smoke test.
- **Section D:** Verifies required packages without overwriting Colab's CUDA PyTorch build.
- **Section E:** Verifies `UNetCategoryDataModule(category="metal_nut")` (`234` train / `49` val), checks Metal Nut augmentation rules (`allow_vertical_flip=True`, `allow_rotation_90=True`), verifies split disjointness, and executes a **1-batch CUDA forward/loss/backward memory preflight** at `COLAB_BATCH_SIZE = 8` (reporting exact peak VRAM usage to confirm `batch_size=8` fits safely before full training).
- **Section F:** Initializes independent `ResNet18UNet(category="metal_nut", freeze_encoder=False)` and `TrainingConfig` (`40` max epochs, patience `10`, `batch_size=8`, `AdamW` `1e-4 / 3e-4`, `weight_decay=1e-4`, `grad_clip=1.0`, `cosine`, `float32`).

---

## 7. Manually Start Metal Nut Training

1. Only after Sections **A–F** pass cleanly, run **Section G — Training Cell**.
2. Training calls `UNetTrainer.fit()` and logs train/val losses and validation segmentation metrics after each epoch.
3. Then run **Section H** (validation-only threshold sweep & deterministic inference check) and **Section I** (plots & Drive backup).

---

## 8. Where Checkpoints and Reports Are Saved

Section I saves all outputs under persistent Google Drive storage:

```text
My Drive/VisionInspect_AI/experiments/unet/metal_nut/
├── unet_metal_nut.pt             # Best validation checkpoint
├── training_history.json         # Per-epoch loss & metric log
├── experiment_config.json        # Full model/training config & manifest hashes
├── validation_metrics.json       # Full validation report at selected threshold
├── threshold_sweep.json          # Complete validation probability threshold sweep
├── environment_details.json      # Colab GPU & Python/PyTorch versions
├── loss_and_metrics_curves.png   # Loss & validation Dice/IoU curves
├── threshold_sweep_curve.png     # Threshold sweep curve
└── artifact_sha256_manifest.json # SHA-256 checksums for all saved outputs
```

Download these artifacts to your local `artifacts/models/unet/metal_nut/` and `artifacts/reports/unet/metal_nut/` directories once training finishes.

---

## 9. Troubleshooting (No GPU or CUDA Out-Of-Memory)

- **`CUDA GPU is NOT available!` in Section C:**
  - Open **Runtime → Change runtime type → GPU**, save, and run **Runtime → Restart session**, then re-run Sections **A–F**.
- **`CUDA OutOfMemoryError` in Section E (Preflight) or Section G (Training):**
  - Do **not** continue with partial state. Click **Runtime → Restart session**.
  - Review the GPU memory reported in Section C and peak allocation in Section E. If your GPU has limited VRAM, explicitly update `COLAB_BATCH_SIZE = 4` in **Section E**, re-run preflight to verify safe headroom, and document the change before running **Section G**.
