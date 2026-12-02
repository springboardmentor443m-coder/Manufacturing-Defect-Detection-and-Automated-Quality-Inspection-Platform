# VisionInspect AI 🔍⚙️

AI-powered manufacturing defect detection and automated quality inspection platform built with **Next.js 14**, **FastAPI**, and a **GPU-accelerated PyTorch + Anomalib inference service** (`U-Net v2` + `PatchCore`).

> [!IMPORTANT]
> **Current Model Scope:** Trained and validated on **MVTec AD `bottle`** images only (Protocol B custom split). Results on other products or camera setups are not reliable and will trigger an out-of-domain warning when PatchCore distances fall outside the validated distribution.

---

## Architecture & Technology Stack

- **ML Inference Service (`.venv`, Port `8001`)**: PyTorch (`2.14.1+cu126`), `segmentation_models_pytorch` (ResNet34 U-Net v2), `anomalib` (`2.7.1` PatchCore `wide_resnet50_2`), OpenCV, Albumentations, FastAPI + Uvicorn. Verifies frozen checkpoint SHA-256 hashes at startup.
- **Backend API (Port `8000`)**: Python 3.11+, FastAPI (Application Factory), SQLAlchemy 2.0, Alembic (`0001`–`0004`), PostgreSQL 15 with automatic SQLite fallback (`visioninspect.db`), JWT Authentication (bcrypt + PyJWT), Role-Based Access Control (RBAC), OpenCV preprocessing & optical quality assessment, `httpx` client calling the ML service.
- **Frontend (Port `3000`)**: Next.js 14 (App Router), React 18, TypeScript, Tailwind CSS, Lucide React icons. Includes Inspection Detail AI Overlays (`Original`, `U-Net Mask`, `PatchCore Heatmap`, `Combined`) and a batch `/test-check` evaluation page with CSV ground-truth comparison and CSV export.
- **DevOps**: Docker, Docker Compose, Windows PowerShell / `.bat` launchers.

---

## Repository Structure

```
Vision-InspectAI/
├── backend/                          # FastAPI Application (Port 8000)
│   ├── alembic/                      # Database migrations (0001..0004)
│   ├── app/
│   │   ├── api/v1/endpoints/         # auth, health, inspections (+ /analyze, /analyze/batch), products, users
│   │   ├── core/config.py            # Settings including ML_INFERENCE_URL & ML_INFERENCE_TIMEOUT_S
│   │   ├── db/session.py             # PostgreSQL + automatic SQLite fallback & Phase 5 column checks
│   │   ├── models/                   # User, Product, Inspection (+ ml_analysis, ground_truth_*), Defect, Report
│   │   ├── processing/               # OpenCV preprocessing pipeline & optical quality metrics
│   │   ├── schemas/                  # Pydantic request/response schemas
│   │   └── main.py                   # App factory, CORS, /uploads static files
│   ├── scripts/seed.py               # Database seeder (Admin, Supervisor, Engineer, Sample Data)
│   └── .env.example
├── frontend/                         # Next.js 14 App Router (Port 3000)
│   ├── src/app/(dashboard)/
│   │   ├── dashboard/                # Overview & KPIs
│   │   ├── inspections/              # Queue & [id] detail view with Analyze button + AI overlay toggles
│   │   ├── upload/                   # Multi-file upload + optional ground-truth label/defect type
│   │   ├── test-check/               # Batch Test-Set Check page (multi-upload, CSV labels, metrics, export)
│   │   ├── products/                 # Product catalog (Supervisor, Admin)
│   │   ├── users/                    # User management (Admin only)
│   │   └── reports/                  # Quality reports (Supervisor, Admin)
│   └── src/components/               # Sidebar, Navbar, ProtectedRoute
├── ml/                               # ML Pipelines, Verification & Inference Service
│   ├── dataset/                      # Discovery, Protocol B manifest builder, visual QA
│   ├── train/                        # bottle_unet_v2.py, bottle_patchcore.py, summarize_v2.py
│   ├── inference_service/            # Port 8001 FastAPI service (app.py, test_inference_service.py)
│   ├── manifests/                    # Protocol B CSV manifests (bottle train/val/test)
│   ├── models/registry.json          # Model registry with frozen SHA-256 hashes & preprocessing contracts
│   ├── outputs/bottle/               # U-Net v2 seeds, PatchCore artifacts, test_eval/PROTOCOL.md & RESULTS.md
│   ├── freeze_unet_v2.py             # Model freezing script
│   ├── eval_bottle_test.py           # Held-out test evaluation script
│   └── verify_phase5_e2e.py          # Live HTTP end-to-end verification (8001 + 8000)
├── start_inference_service.ps1       # One-command PowerShell launcher for ML service (port 8001)
├── start_inference_service.bat       # Batch launcher for ML service (port 8001)
├── docker-compose.yml                # PostgreSQL 15 container
└── README.md
```

---

## Dual-Model ML Pipeline & Verified Results (`bottle`, Protocol B)

### Inference Decision Rule (Fixed by Design)
1. **PatchCore (`wide_resnet50_2`, `layer2+layer3`, `coreset=0.1`, `256x256` no crop)** computes an image-level nearest-neighbor distance score (`threshold = 41.9223`):
   - If `patchcore_score >= 41.9223` $\rightarrow$ **`FAIL`** (U-Net mask provides pixel area, bounding box, and centroid).
2. **U-Net v2 (`resnet34`, `256x256` RGB, reflection padding, 4-view TTA, `4 px` border margin, `100 px` min area)** computes pixel probabilities (`threshold = 0.40`):
   - If PatchCore passes (`< 41.9223`) **and** U-Net flags a defect component $\rightarrow$ **`REVIEW`** (manual operator check).
   - If neither flags $\rightarrow$ **`PASS`**.

### Frozen Model Summary & Held-Out Test Performance ($N = 32$: 20 Normal, 12 Defective)
| Model / Rule | Validation ($N=43$) | Held-Out Test ($N=32$) | Notes |
| :--- | :---: | :---: | :--- |
| **PatchCore Image Detection (Rule A)** | AUROC `1.0000` · F1 `1.0000` | AUROC `1.0000` · F1 `1.0000` (`FAR 0.0000`) | 0 misses, 0 false alarms (`32.85 ms/img`) |
| **U-Net v2 Image Detection (Rule B)** | AUROC `1.0000` · F1 `1.0000` | AUROC `1.0000` · F1 `0.9600` (`FAR 0.0500`) | 0 misses, 1 false alarm (`good/006.png`) |
| **U-Net v2 Pixel Segmentation** | Dice `0.9118` | Dice **`0.8908 ± 0.0721`** · IoU `0.8105` | 0 empty predictions (`37.81 ms/img`) |
| **PatchCore Pixel Segmentation** | Dice `0.7922` | Dice `0.6625 ± 0.1585` · IoU `0.5131` | Uncalibrated NN distances; coarser boundaries |

*Full protocol, confidence intervals, per-defect breakdowns, and error analysis gallery are in [`ml/outputs/bottle/test_eval/RESULTS.md`](ml/outputs/bottle/test_eval/RESULTS.md).*

---

## Defect Severity Scoring (Database `Defect` Records)

$$\text{Severity (0-100)} = \text{Size} \times 0.30 + \text{Location} \times 0.25 + \text{DefectType} \times 0.25 + \text{Confidence} \times 0.20$$

---

## Quickstart Guide (Windows PowerShell)

### 1. Database (PostgreSQL or Automatic SQLite Fallback)
If using Docker PostgreSQL:
```powershell
docker compose up -d
docker compose ps
```
*(If PostgreSQL on port `5432` is not running, the backend automatically falls back to local SQLite at `backend/visioninspect.db`, creates tables, and seeds default users.)*

---

### 2. Start the ML Inference Service (Terminal 1 — Port `8001`)
From the repository root (uses the GPU-enabled `.venv`):
```powershell
.\start_inference_service.ps1
```
- Health Check (verifies frozen SHA-256 hashes): [http://localhost:8001/health](http://localhost:8001/health)

---

### 3. Start the Backend API (Terminal 2 — Port `8000`)
```powershell
cd backend
# Run migrations (when using PostgreSQL):
python -m alembic upgrade head
# Start FastAPI server:
python -m uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```
- Swagger Docs: [http://localhost:8000/api/v1/docs](http://localhost:8000/api/v1/docs)
- Health Check: [http://localhost:8000/api/v1/health](http://localhost:8000/api/v1/health)

---

### 4. Start the Frontend (Terminal 3 — Port `3000`)
```powershell
cd frontend
npm install
npm run dev
```
- Web App: [http://localhost:3000](http://localhost:3000)
- Batch Test-Set Evaluation Page: [http://localhost:3000/test-check](http://localhost:3000/test-check)
- Manual Review Queue Page: [http://localhost:3000/review-queue](http://localhost:3000/review-queue)
- Admin Decision Rules Config Page: [http://localhost:3000/admin/decision-config](http://localhost:3000/admin/decision-config)

---

## Phase 6: Severity Scoring, Decision Engine & Manual Review (`bottle`)

The quality decision layer sits in `backend/app/quality/` and is configured via [decision_config.yaml](backend/app/quality/decision_config.yaml) (editable in UI at `/admin/decision-config` by `admin` only).

### 1. Severity Sub-Scores (`0–100`) & Explicit Assumptions
Each connected defect component is scored individually on four `0–100` sub-scores, and the highest component severity becomes the inspection severity (`Low: 0–39`, `Medium: 40–59`, `High: 60–79`, `Critical: 80–100`):
1. **Size (`compute_size_score`)**: Defect area as a percentage of the bottle region (`100%` of frame by default), mapped via a monotonically non-decreasing piecewise-linear `size_curve`.
2. **Location (`compute_location_score`)**: Radial zone overlap across the component bounding box.
   - **Explicit Assumption**: MVTec AD defines no factory critical zones, so `decision_config.yaml` defines our own concentric zones centered on `256×256`: `mouth_rim` (`0–42 px` radius, score `90`), `bottle_body` (`42–92 px`, score `70`), and `outer_background` (`>= 92 px`, score `40`).
3. **Defect Type (`compute_defect_type_score`)**:
   - **Explicit Assumption**: The frozen models are anomaly/segmentation models and do **not** classify defect types. Defect-type weights (`broken_large: 90`, `contamination: 80`, `broken_small: 65`, `unknown_default: 60`) are our own engineering definition and use user-entered labels only; missing labels are recorded as `type unknown` (never guessed).
4. **Confidence (`compute_confidence_score`, `pdf_mode` only)**: Linearly normalizes PatchCore score against the frozen validation score bounds (`[19.8965, 67.2049]`), clipped to `0–100`.

### 2. Selectable Modes (`guide_mode` vs `pdf_mode`)
- **`guide_mode` (default)**: `0.40 * Size + 0.30 * Location + 0.30 * DefectType` (model confidence excluded from severity).
- **`pdf_mode`**: `0.30 * Size + 0.25 * Location + 0.25 * DefectType + 0.20 * Confidence`.
  - *Worked example note*: With `(Size=85, Location=90, Type=95, Confidence=92)`, the exact formula gives `0.30(85) + 0.25(90) + 0.25(95) + 0.20(92) = 90.15` (`Critical`), whereas the printed `88` in older specification text does not match those weights.

### 3. Decision Rules & Independent Review Triggers
- **FAIL Candidates** (PatchCore flagged): `Critical -> REJECT` (alert + containment workflow), `High -> REWORK`, `Medium -> REVIEW`, `Low -> PASS` (`ACCEPT WITH NOTE`, logged).
- **Review Triggers** (route directly to `REVIEW` & `/review-queue` regardless of severity):
  1. `out_of_domain` (PatchCore score far outside validation range)
  2. `borderline_patchcore` (passes within `patchcore_borderline_margin = 4.0` below threshold `41.9223`)
  3. `models_disagree` (`patchcore_flag != unet_flag`)
  4. `border_touching` (component bounding box reaches the `4 px` active edge margin)
  5. `type_unknown` (detected defect has no user-entered label)
- Every automated evaluation and manual `confirm` / `override` / `resolve` action (with mandatory comment) is written immutably to `decision_audit_logs`.

### 4. Phase 6 Verification Commands (PowerShell)
```powershell
# Run Phase 6 unit tests (PDF worked example, guide_mode, edge cases, monotonicity)
cd backend; python -m pytest tests/test_quality_engine.py -v

# Run Phase 6 E2E verification on validation manifest images + review queue + audit logs
python ml/verify_phase6_e2e.py
```

---

## Roles & Seeded Default Credentials

| Role | Email | Password | Allowed Access |
| :--- | :--- | :--- | :--- |
| **Admin** | `admin@visioninspect.ai` | `Admin@123` | Full access + User Management + Decision Config (`/admin/decision-config`) + Review/Resolve |
| **Supervisor** | `supervisor@visioninspect.ai` | `Super@123` | Inspections, Test-Set Check, Upload, Products, Reports, Review Queue + Resolve Disagreements |
| **Quality Engineer** | `qe@visioninspect.ai` | `Engineer@123` | Dashboard, Inspections, Test-Set Check, Upload, Review Queue (Confirm/Override) |

---

## Platform Implementation Status
- [x] **Phase 1**: Core FastAPI + Next.js platform, PostgreSQL/SQLite, Alembic migrations, JWT RBAC.
- [x] **Phase 2 & 3**: Dataset discovery, Protocol B manifests, OpenCV preprocessing pipeline, optical quality assessment, batch uploads.
- [x] **Phase 4A–4C**: U-Net v2 (3-seed training, border-artifact cure, fair V1 comparison) + PatchCore (`wide_resnet50_2`) + frozen held-out test evaluation for `bottle`.
- [x] **Phase 5**: Standalone CUDA ML Inference Service (`8001`), backend HTTP `/analyze` & `/analyze/batch` integration, inspection detail AI overlays, and `/test-check` batch evaluation UI.
- [x] **Phase 6**: Configurable YAML severity scoring (`guide_mode` & `pdf_mode`), quality decision engine with 5 review triggers, manual review queue & supervisor disagreement resolution, audit log history, and Admin rule editor UI.
