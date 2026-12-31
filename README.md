# VisionInspect AI — 7-category manufacturing quality inspection platform

A full-stack research-prototype application aligned to the main project requirements PDF. The application is configured for exactly these MVTec AD product categories:

- `bottle`
- `metal_nut`
- `hazelnut`
- `carpet`
- `toothbrush`
- `leather`
- `wood`

## Included application modules

- **User management:** account registration, JWT login, first-account administrator bootstrap, engineer/supervisor/admin roles, administrator-only user listing/creation/role changes.
- **Image acquisition:** validated image uploads, multi-image batch workflow (sequentially submits each selected image), and camera-capture simulation by capturing on a device then selecting the image.
- **Image processing / inference:** separate PatchCore and U-Net inference paths, category/model registry, heatmap, binary mask and overlay artifact generation where compatible model files are present. Model transforms include resizing and normalization. Image enhancement/noise-removal helpers can be extended per product/camera; they are not a separately calibrated industrial pipeline in this prototype.
- **Defect detection/localization:** model output score map, anomaly score and localized region artifacts.
- **Quality assessment:** connected-region measurement, weighted severity score (size 30%, location 25%, defect type 25%, confidence 20%), severity band and pass/review/rework/reject recommendation. The default location/type inputs are prototype proxies and require factory-specific calibration.
- **Reporting:** inspection history and PDF report endpoints, plus original/heatmap/mask/overlay artifact endpoints.
- **Manufacturing analytics:** inspection totals, pass/review/rework/reject counts, defect rate, category volume and daily trends.
- **Professional responsive dashboard:** overview, new inspection, batch upload, history/search, model registry, analytics charts and admin user management.
- **Deployment preparation:** Docker Compose, backend Dockerfile, PostgreSQL service, environment templates and PowerShell launch scripts.

## Important model-artifact requirement

The ZIP intentionally does **not** contain your trained weights or the MVTec dataset. Copy your existing artifacts into the backend folders below; do not retrain them just to use this application:

```text
backend/trained_models/
  patchcore/
    bottle/memory_bank.npy
    metal_nut/memory_bank.npy
    hazelnut/memory_bank.npy
    carpet/memory_bank.npy
    toothbrush/memory_bank.npy
    leather/memory_bank.npy
    wood/memory_bank.npy
  unet/
    <category>/<compatible_checkpoint>.pth
    toothbrush/normal_template.npz  # optional normal-image probability reference
    wood/normal_template.npz
  classifier/
    resnet18_best.pth   # ResNet18 checkpoint with embedded class_to_idx label map
```

PatchCore expects the implementation's documented 1536-dimensional Wide-ResNet-50-2 layer2/layer3 feature bank and matching preprocessing. U-Net currently supports the custom DoubleConv encoder-decoder checkpoint architecture defined in `backend/app/services/inference.py`. Your ResNet18 U-Net variants may need a matching architecture adapter; do not rename a checkpoint and assume it is compatible. Confirm every selected checkpoint using the model registry and a known test image.

For toothbrush and wood, `normal_template.npz` stores the mean U-Net probability map from normal calibration images only (no defect labels and no checkpoint weight changes). It enables a normal-reference residual check so weak defects are not missed by a stable U-Net baseline/border response, and acts as a secondary confirmation when PatchCore is selected. Built-in PatchCore thresholds and residual thresholds are normal-calibration defaults in `backend/app/services/inference.py`; optional per-category overrides are listed in `backend/.env.example`.

The ResNet18 defect-type classifier is enabled when a compatible classifier checkpoint with an embedded `class_to_idx` label map (or a sidecar `labels.json`/`label_map.json`) is placed in `backend/trained_models/classifier/`. The backend validates the checkpoint and label map and never invents labels; predictions below the confidence threshold (`CLASSIFIER_CONFIDENCE_THRESHOLD`, default `0.60`) or with a category mismatch are routed to manual review without assigning a semantic defect label.

## Run locally on Windows

### 1. Backend (Python 3.12 recommended)

```powershell
cd VisionInspect_AI_Complete\backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python -m uvicorn app.main:app --reload
```

API docs: http://127.0.0.1:8000/docs

### 2. Frontend (new terminal)

```powershell
cd VisionInspect_AI_Complete\frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Open the Vite URL shown in the terminal (normally http://localhost:5173). The first account registered becomes administrator; subsequent public registrations are assigned the engineer role. Admins can manage roles from User Management.

### 3. PostgreSQL / Docker

```powershell
cd VisionInspect_AI_Complete
docker compose up --build
```

Set a strong `SECRET_KEY`, database password and allowed frontend origins in the environment before any shared or production deployment. SQLite is used by default for local development; Docker Compose provides PostgreSQL.

## Model integration and validation checklist

1. Copy the seven existing PatchCore memory banks and compatible U-Net checkpoints into the paths above.
2. Open **AI model registry** and confirm each expected artifact is reported available.
3. Run known normal and defective examples for each category and model independently.
4. Compare anomaly scores, masks and heatmaps with the supplied ground truth; calibrate category-specific thresholds on validation data only.
5. Confirm false positives, false negatives, pixel/image AUROC, precision, recall, F1 and inference latency. Do not treat raw anomaly scores as calibrated probabilities.
6. Calibrate product-specific critical regions and severity rules with the factory/guide. The default location/type scores are placeholders, not validated production measurements.
7. Validate batch behavior, role permissions, PDF output, analytics and database persistence.
8. Configure and test a real camera/industrial camera integration if required; this build provides image-capture simulation through browser/device file selection.
9. Configure AWS/Azure infrastructure and credentials separately. Docker assets are deployment preparation, not proof of a cloud deployment.

## Safety and validation notice

This is a research/academic prototype. It is not certified for safety-critical or autonomous factory release decisions. A human quality engineer should review uncertain and high-severity cases. Real-world deployment requires security review, model validation, calibrated thresholds, traceable audit logs, camera/lighting qualification and factory-specific acceptance testing.

## Features requiring additional trained assets or engineering before claiming full production completion

The main requirements PDF also names dedicated noise-removal/enhancement processing, object detection, and defect-type classification. This project includes a ResNet18 defect-type classifier adapter that reads the checkpoint label map and routes uncertain/mismatched predictions to manual review; the remaining gaps are a YOLO/object-detection checkpoint, a factory camera SDK, and calibrated denoising/enhancement settings. PatchCore/U-Net inference adapters require the actual compatible checkpoints and must be validated end-to-end. The severity rule uses the PDF's 30/25/25/20 weighting and Critical/High/Medium/Low bands, but unavailable confidence/type/location measurements must be calibrated before factory release decisions. Raw anomaly scores are not probabilities; uncertain defect cases are sent to manual review.
