# VisionInspect AI

**Intelligent Defect Detection & Automated Quality Inspection Platform**

VisionInspect AI is an academic research prototype for manufacturing defect detection and automated quality inspection trained on the **MVTec AD** dataset across three product categories: **Bottle**, **Metal Nut**, and **Tile**. It pairs **PatchCore** (normal-only anomaly detection) and **U-Net** (supervised defect segmentation) with OpenCV defect localization, configurable quality-control rules, interactive analytics, and downloadable inspection reports.

> **Technical Disclaimer:** VisionInspect AI is an academic research prototype trained on MVTec AD and is **not** a validated safety-critical industrial inspection system. Model anomaly/probability scores and calibrated thresholds support automated anomaly-detection decisions and do not measure physical defect severity. All spatial measurements are reported in pixels; millimeter measurements require camera calibration.

---

## 1. Key Features

- **Multi-Category Inspection:** Supports **Bottle**, **Metal Nut**, and **Tile** with category-specific checkpoints, preprocessing, and calibrated thresholds.
- **Dual Model Support:**
  - **PatchCore:** ResNet18 (`layer2 + layer3`) feature extraction with category-specific normal-image memory banks (`3000 x 384`) and nearest-neighbor anomaly scoring.
  - **U-Net:** 4-stage encoder-decoder segmentation (`32–512` channels for Bottle; `64–1024` channels for Metal Nut and Tile) producing pixel-level probability maps.
- **Visual Localization & Measurements:** Generates defect heatmaps, binary masks, bounding-box overlays, total defect pixel area, percentage coverage, and connected-component region counts via OpenCV.
- **Quality-Control Decision Engine:** Routes inspections to **`PASS`**, **`REVIEW`**, **`REWORK`**, or **`REJECT`** using configurable thresholds and category/model-aware rules.
- **Inspection History & Interactive Analytics:** Filterable, sortable inspection history with record deletion and artifact cleanup, plus interactive Recharts dashboards.
- **Downloadable Reports:** Generates standalone **HTML** reports (with embedded visual artifacts) and structured **JSON** reports for every inspection.

---

## 2. Technology Stack

| Layer | Technologies |
| --- | --- |
| **Frontend** | React, Vite, Tailwind CSS, Recharts, Lucide Icons, Axios |
| **Backend** | Python, FastAPI, PyTorch, Torchvision, OpenCV, NumPy, Pillow |
| **Database** | SQLAlchemy ORM with SQLite (`backend/visioninspect.db`) |

---

## 3. Notebooks (`notebooks/`)

The `notebooks/` directory contains all nine Kaggle training and evaluation notebooks:

1. `01-dataset-exploration.ipynb` — Dataset exploration and Bottle split manifest generation.
2. `02-image-preprocessing.ipynb` — Image preprocessing verification for Bottle.
3. `03-unet-training.ipynb` — Bottle U-Net supervised segmentation training.
4. `04-patchcore-training.ipynb` — Bottle PatchCore memory bank construction and threshold calibration.
5. `05-model-evaluation-comparison.ipynb` — Bottle U-Net vs. PatchCore evaluation and comparison.
6. `06-metalnut-training.ipynb` — Metal Nut PatchCore and U-Net training.
7. `07-metalnut-evaluation.ipynb` — Metal Nut threshold calibration and model evaluation.
8. `08-tile-training.ipynb` — Tile PatchCore and U-Net training.
9. `09-tile-evaluation.ipynb` — Tile threshold calibration and model evaluation.

---

## 4. Model Checkpoints

Live inference requires all **six trained PyTorch checkpoints** locally. Model weight files (`models/**/*.pth`, `models/**/*.pt`) are excluded from GitHub via `.gitignore`. Place the exported checkpoints in `models/` as shown below:

```text
models/
├── bottle/
│   ├── patchcore_bottle.pth
│   └── unet_bottle.pth
├── metal_nut/
│   ├── patchcore_metal_nut.pth
│   └── unet_metal_nut.pth
└── tile/
    ├── patchcore_tile.pth
    └── unet_tile.pth
```

If any required checkpoint is missing, the backend returns HTTP `503 Service Unavailable` with instructions rather than fabricating predictions.

---

## 5. Project Structure

```text
Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform/
├── notebooks/                  # Kaggle training & evaluation notebooks (01–09)
├── models/                     # Local trained .pth checkpoints (gitignored)
│   ├── bottle/
│   ├── metal_nut/
│   └── tile/
├── backend/                    # FastAPI + PyTorch + OpenCV + SQLite API
│   ├── app/
│   │   ├── api/routes/         # inspections, analytics, models, settings
│   │   ├── core/               # environment & path configuration
│   │   ├── database/           # SQLAlchemy engine & InspectionRecord ORM
│   │   ├── schemas/            # Pydantic request/response schemas
│   │   ├── services/           # patchcore, unet, image_processing, quality_rules, report_service
│   │   └── utils/              # upload & image validation
│   ├── scripts/                # standalone evaluation utilities
│   ├── tests/                  # pytest unit & integration tests
│   ├── requirements.txt
│   └── .env.example
├── frontend/                   # React + Vite + Tailwind CSS + Recharts UI
│   ├── src/
│   │   ├── api/                # Axios API client
│   │   ├── components/         # Layout, Logo, DecisionBadge, ChartHelpers
│   │   └── pages/              # Dashboard, New Inspection, Results, History, Analytics, Models, Settings
│   ├── .env.example
│   └── package.json
├── .gitignore
├── LICENSE
└── README.md
```

---

## 6. Running Locally

### Backend (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API documentation is available at `http://127.0.0.1:8000/docs`.

### Frontend (React + Vite)

Open a second terminal:

```powershell
cd frontend
npm install
Copy-Item .env.example .env
npm run dev
```

Open `http://localhost:5173` in your browser to land directly on the **Dashboard** (`Inspection Overview`), with direct navigation to **New Inspection**, **Inspection Results**, **Inspection History**, **Analytics**, **Model Information**, and **Settings**.

---

## 7. Testing

### Backend Tests

```powershell
cd backend
python -m pytest -v
```

### Frontend Production Build

```powershell
cd frontend
npm run build
```
