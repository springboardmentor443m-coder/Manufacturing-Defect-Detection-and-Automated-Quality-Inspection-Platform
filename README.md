# VisionInspect AI

AI-powered manufacturing defect detection and quality inspection. Upload a product image and get a `PASS` / `REWORK` / `REVIEW` / `REJECT` decision, defect overlays, a severity score, and a full audit trail.

> **Scope:** Trained and validated on **MVTec AD `bottle`** images only. Other products or camera setups are not supported and will trigger an out-of-domain warning.

---

## How It Works

```text
Browser (Next.js, :3000) -> Backend (FastAPI + database, :8000) -> ML service (PyTorch, :8001)
```

Two models work together:
- **PatchCore** learns what a normal bottle looks like and flags anything different.
- **U-Net v2** outlines the defect to give its area and position.

### Workflow

```text
Upload image
   |
   v
Validate + preprocess (OpenCV) -> image quality report
   |
   v
ML service: PatchCore (pass/fail score) + U-Net (defect mask)
   |
   v
Severity scoring (size, location, defect type)
   |
   v
Decision: PASS / REWORK / REVIEW / REJECT
   +--> REVIEW: manual review queue (confirm or override with a comment)
   +--> REJECT: alert
   |
   v
Audit log (every automatic and manual decision)
```

1. **Upload:** A user uploads one image or a batch, optionally with a known label for later comparison.
2. **Validate and preprocess:** The file is checked, then denoised and contrast-enhanced, and a quality report (blur, brightness, contrast, noise) is produced.
3. **Detect:** PatchCore scores the image. A high score means `FAIL`. The U-Net outlines the defect and gives its area and position.
4. **Score severity:** Each defect gets a `0–100` score from its size, location, and type.
5. **Decide:** The score and detection results give the final decision (see table below). If only the U-Net flags an image, it goes to `REVIEW`. If neither flags it, it is `PASS`.
6. **Review:** Engineers and supervisors confirm or override `REVIEW` cases, with a mandatory comment.
7. **Record:** Every automatic and manual decision is saved in the audit log.

---

## Project Structure

```text
Vision-InspectAI/
├── backend/                     # FastAPI app (port 8000)
│   ├── alembic/                 # Database migrations (0001-0005)
│   ├── app/
│   │   ├── api/v1/endpoints/    # auth, health, inspections, products, users, quality
│   │   ├── core/                # Settings (config.py)
│   │   ├── db/                  # Database session (PostgreSQL with SQLite fallback)
│   │   ├── models/              # User, Product, Inspection, Defect, Report, audit log
│   │   ├── processing/          # OpenCV preprocessing and image quality metrics
│   │   ├── quality/             # Severity scoring, decision engine, decision_config.yaml
│   │   ├── schemas/             # Request/response schemas
│   │   └── main.py              # App factory, CORS, static file serving
│   ├── scripts/                 # seed.py (demo users and sample data), camera simulator
│   ├── tests/                   # Unit tests (quality metrics, severity and decisions)
│   └── .env.example
├── frontend/                    # Next.js app (port 3000)
│   └── src/
│       ├── app/(dashboard)/     # dashboard, inspections, upload, test-check,
│       │                        # review-queue, admin/decision-config,
│       │                        # products, users, reports
│       └── components/          # Sidebar, Navbar, ProtectedRoute
├── ml/                          # Machine learning
│   ├── dataset/                 # Dataset discovery, split manifest builder, visual QA
│   ├── train/                   # U-Net v2 and PatchCore training, summary scripts
│   ├── inference_service/       # ML service (port 8001)
│   ├── manifests/               # Train / validation / test split CSVs
│   ├── models/registry.json     # Model registry with checkpoint hashes
│   ├── outputs/bottle/          # Trained models, evaluation reports
│   ├── freeze_unet_v2.py        # Freezes the chosen U-Net checkpoint
│   ├── eval_bottle_test.py      # One-time held-out test evaluation
│   └── verify_phase5_e2e.py, verify_phase6_e2e.py  # End-to-end checks
├── data/                        # MVTec AD dataset (git-ignored)
├── uploads/                     # Uploaded and processed images (git-ignored)
├── start_inference_service.ps1  # Launches the ML service (also a .bat version)
├── docker-compose.yml           # PostgreSQL container
└── README.md
```

---

## Quick Start (Windows PowerShell)

Run each step in its own terminal from the repository root.

### 1. Database *(optional; the backend falls back to SQLite if PostgreSQL is not running)*
```powershell
docker compose up -d
```

### 2. ML Service *(uses the GPU-enabled `.venv`)*
```powershell
.\start_inference_service.ps1
```

### 3. Backend
```powershell
cd backend
python -m alembic upgrade head
python -m uvicorn app.main:app --reload --port 8000
```

### 4. Frontend
```powershell
cd frontend
npm install
npm run dev
```

Open [http://localhost:3000](http://localhost:3000). API docs are at [http://localhost:8000/api/v1/docs](http://localhost:8000/api/v1/docs).

---

## Demo Accounts

| Role | Email | Password |
| :--- | :--- | :--- |
| **Admin** | `admin@visioninspect.ai` | `Admin@123` |
| **Supervisor** | `supervisor@visioninspect.ai` | `Super@123` |
| **Quality Engineer** | `qe@visioninspect.ai` | `Engineer@123` |

> These are for local demos only. Change them and the JWT secret before any deployment.

---

## Severity and Decisions

Each detected defect gets a `0–100` severity score. By default (`guide_mode`) it combines **size (40%)**, **location (30%)**, and **defect type (30%)**; model confidence is not part of severity. An optional `pdf_mode` adds a **20% confidence** weight (`30% / 25% / 25% / 20%`), following the original project spec. Weights, critical zones, and type scores are configurable by an admin in [decision_config.yaml](backend/app/quality/decision_config.yaml) (or `/admin/decision-config`).

| Severity | Action |
| :--- | :--- |
| **Critical (80–100)** | `REJECT` + alert |
| **High (60–79)** | `REWORK` |
| **Medium (40–59)** | `REVIEW` |
| **Low (0–39)** | `PASS` with note |

Borderline scores, model disagreement, unknown defect type, border-touching defects, and out-of-domain images are always sent to the review queue (`/review-queue`). Every automatic decision and manual review is stored in an audit log.

> **Note on assumptions:** The critical-zone map and defect-type scores are our own assumptions (MVTec AD defines neither), not validated factory values.

---

## Results

### 1. Trained Bottle Models (Validation Split, $N = 43$: 31 Normal, 12 Defective)
Logged in [registry.json](ml/models/registry.json):

| Model | Backbone / Setup | Image AUROC | Defective Pixel Dice | Defective Pixel IoU | Normal FP Rate |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **U-Net v1** (`bottle_unet`) | `resnet18`, `256×256`, thr `0.50` | — | `0.2865` | `0.1672` | `0.0000` |
| **U-Net v2 (3-seed mean)** | `resnet34`, `256×256`, 4px border margin | — | `0.9082 ± 0.0031` | `0.8334 ± 0.0050` | `0.0000` |
| **U-Net v2 Frozen** (`seed_42`, epoch 46) | `resnet34`, thr `0.40`, min area `100`, 4-view TTA | `1.0000` | `0.9118` | `0.8395` | `0.0000` |
| **PatchCore Frozen** | `wide_resnet50_2` (`layer2`/`layer3`), coreset `0.1`, img thr `41.9223`, pix thr `38.4844` | `1.0000` | `0.7922` | `0.6605` | `0.0000` |

### 2. Frozen Held-Out Test Evaluation (`bottle`, Protocol B, $N = 32$)
Evaluated once on [manifest_bottle_test.csv](ml/manifests/manifest_bottle_test.csv) (`20` normal, `12` defective: `4` `broken_large`, `4` `broken_small`, `4` `contamination`). Full report in [RESULTS.md](ml/outputs/bottle/test_eval/RESULTS.md).

| Model / Rule | Image AUROC | Precision | Recall | F1 | Normal False-Alarm Rate | Defective Pixel Dice | Defective Pixel IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PatchCore Frozen** *(Rule A)* | `1.0000` | `1.0000` | `1.0000` | `1.0000` | `0.0000` (`0/20`) | `0.6625 ± 0.1585` | `0.5131 ± 0.1508` |
| **U-Net v2 Frozen** *(Rule B)* | `1.0000` | `0.9231` | `1.0000` | `0.9600` | `0.0500` (`1/20`) | `0.8908 ± 0.0721` | `0.8105 ± 0.1142` |
| **Combined (Both AND)** *(Rule D)* | — | `1.0000` | `1.0000` | `1.0000` | `0.0000` (`0/20`) | — | — |

Per-defect-type pixel segmentation on held-out test ($n = 4$ each):
- **`broken_large`:** U-Net v2 Dice `0.8968` (IoU `0.8152`) | PatchCore Dice `0.7455` (IoU `0.5954`)
- **`broken_small`:** U-Net v2 Dice `0.8837` (IoU `0.7998`) | PatchCore Dice `0.7473` (IoU `0.5985`)
- **`contamination`:** U-Net v2 Dice `0.8918` (IoU `0.8163`) | PatchCore Dice `0.4948` (IoU `0.3453`)

- **Inference Latency (post warm-up, RTX 3050 6GB):** U-Net v2 (4-view TTA) `37.81 ms/img`, PatchCore `32.85 ms/img`, combined pipeline `70.72 ms/img`, peak GPU VRAM `721.2 MiB`.
- **95% Wilson CI note:** With `12` defective and `20` normal test images, `1.0000` recall has a 95% Wilson CI of `[0.758, 1.000]` and `0.0000` false-alarm rate has `[0.000, 0.161]`.

### 3. Phase 6 Severity & Decision Validation (`manifest_bottle_val.csv`, `6` Defective + `6` Normal)
Verified end-to-end via `python ml/verify_phase6_e2e.py` (validation split only):

| Defect Type | `guide_mode` Severity | `pdf_mode` Severity | Level | Final Decision |
| :--- | :---: | :---: | :--- | :--- |
| `broken_large` (`012.png`, `015.png`) | `85.34`, `86.67` | `87.12`, `87.53` | Critical | `REJECT` |
| `broken_small` (`004.png`, `007.png`) | `70.60`, `65.41` | `76.53`, `67.32` | High | `REWORK` |
| `contamination` (`000.png`, `005.png`) | `79.89`, `82.09` | `78.31`, `83.95` | High / Critical | `REWORK` / `REJECT` |
| `good` (`6` normal bottles) | `0.00` | `0.00` | Low | `PASS` |

- **Unit tests:** `9/9` passed in [test_quality_engine.py](backend/tests/test_quality_engine.py) (including PDF worked example `90.15` vs printed `88`, area monotonicity, edge cases, and YAML validation).
- **Review queue & audit log:** Unlabeled defective validation samples routed to `/review-queue` (`type_unknown`), confirmed by `quality_engineer` and overridden by `supervisor`, with immutable `DecisionAuditLog` entries recorded.

---

## Limitations

- One product category (`bottle`) from one public dataset.
- Defect type is not classified automatically; unlabeled defects go to manual review.
- Small validation and test sets (`12` defective images each).
- MVTec AD is licensed for non-commercial use.

---

## Status

- [x] Authentication, roles, image upload, OpenCV preprocessing and quality reports
- [x] U-Net v2 and PatchCore trained, frozen and tested on `bottle`
- [x] ML inference service, website integration, batch test page
- [x] Severity scoring, decision engine, review queue, audit log
- [ ] Reports and analytics dashboard
- [ ] Docker deployment (backend, frontend, ML service) and cloud hosting
- [ ] More categories (`metal_nut`, `tile`)
