# VisionInspect AI — Google Colab Tile U-Net Training Guide

This guide walks you step-by-step through running the **Tile** (`tile`) supervised U-Net full fine-tuning baseline on a **Google Colab GPU** runtime.

---

## 1. Where to Find the Generated ZIP Bundle

On your local workstation inside the repository root:

```text
colab_bundle/visioninspect_unet_tile_colab.zip
```

*(If you ever need to regenerate it, run `python scripts/prepare_colab_tile_bundle.py` from the repository root.)*

This portable ZIP contains **only** the files needed for **Tile** training and validation:
- `src/models/unet/`, `src/preprocessing/`, `src/dataset/`
- Derived `tile`-only Protocol B `train_manifest.json` (`243` records: `184` good, `59` defective) and `val_manifest.json` (`52` records: `39` good, `13` defective), preserving original source SHA-256 provenance
- Tile training (`243`) and validation (`52`) images (`840×840` RGB PNG) + binary ground-truth masks (`59 + 13 = 72`)
- Verified ResNet18 checkpoint (`checkpoints/resnet18-f37072fd.pth`)
- `bundle_manifest.json` (SHA-256 checksums) and `requirements_colab.txt`

> **Protocol & Category Isolation:** No `test_manifest.json`, no test images/masks, no Bottle or Metal Nut files, no PatchCore files, and no secrets or `.env` files are included.

---

## 2. Upload the Bundle to Google Drive

1. Open [Google Drive](https://drive.google.com).
2. In **My Drive**, create the folder path:
   `VisionInspect_AI/bundles/`
3. Upload `visioninspect_unet_tile_colab.zip` into `My Drive/VisionInspect_AI/bundles/`.
4. Wait until the upload finishes completely before opening Colab.

---

## 3. Open the Training Notebook in Google Colab

1. Upload `notebooks/unet/colab_tile_training.ipynb` to Google Drive (e.g., `My Drive/VisionInspect_AI/notebooks/`), **or** open [Google Colab](https://colab.research.google.com) → **File → Upload notebook** and select `notebooks/unet/colab_tile_training.ipynb`.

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
- **Section B:** Extracts the ZIP into `/content/visioninspect_tile_work`, verifies every file's byte size and SHA-256 checksum, verifies derived manifest provenance, checks `resnet18-f37072fd.pth` (`f37072fd...`), and confirms `test_manifest.json` is absent.
- **Section C:** Verifies CUDA GPU availability and runs a GPU tensor smoke test.
- **Section D:** Verifies required packages without overwriting Colab's CUDA PyTorch build.
- **Section E:** Verifies `UNetCategoryDataModule(category="tile")` (`243` train / `52` val), checks Tile augmentation rules (`allow_vertical_flip=True`, `allow_rotation_90=True`), verifies split disjointness, and executes a **1-batch CUDA forward/loss/backward memory preflight** at `COLAB_BATCH_SIZE = 8` (reporting exact peak VRAM usage to confirm `batch_size=8` fits safely before full training).
- **Section F:** Initializes independent `ResNet18UNet(category="tile", freeze_encoder=False)` and `TrainingConfig` (`40` max epochs, patience `10`, `batch_size=8`, `AdamW` `1e-4 / 3e-4`, `weight_decay=1e-4`, `grad_clip=1.0`, `cosine`, `float32`).

---

## 7. Manually Start Tile Training

1. Only after Sections **A–F** pass cleanly, run **Section G — Training Cell**.
2. Training calls `UNetTrainer.fit()` and logs train/val losses and validation segmentation metrics after each epoch.
3. Then run **Section H** (validation-only threshold sweep & deterministic inference check) and **Section I** (plots & Drive backup).

---

## 8. Where Checkpoints and Reports Are Saved

Section I saves all outputs under persistent Google Drive storage:

```text
My Drive/VisionInspect_AI/experiments/unet/tile/
├── unet_tile.pt                  # Best validation checkpoint
├── training_history.json         # Per-epoch loss & metric log
├── experiment_config.json        # Full model/training config & manifest hashes
├── validation_metrics.json       # Full validation report at selected threshold
├── threshold_sweep.json          # Complete validation probability threshold sweep
├── environment_details.json      # Colab GPU & Python/PyTorch versions
├── loss_and_metrics_curves.png   # Loss & validation Dice/IoU curves
├── threshold_sweep_curve.png     # Threshold sweep curve
└── artifact_sha256_manifest.json # SHA-256 checksums for all saved outputs
```

Download these artifacts to your local `artifacts/models/unet/tile/` and `artifacts/reports/unet/tile/` directories once training finishes.

---

## 9. Troubleshooting (No GPU or CUDA Out-Of-Memory)

- **`CUDA GPU is NOT available!` in Section C:**
  - Open **Runtime → Change runtime type → GPU**, save, and run **Runtime → Restart session**, then re-run Sections **A–F**.
- **`CUDA OutOfMemoryError` in Section E (Preflight) or Section G (Training):**
  - Do **not** continue with partial state. Click **Runtime → Restart session**.
  - Review the GPU memory reported in Section C and peak allocation in Section E. If your GPU has limited VRAM, explicitly update `COLAB_BATCH_SIZE = 4` in **Section E**, re-run preflight to verify safe headroom, and document the change before running **Section G**.
