# VisionInspect AI

AI-powered manufacturing defect detection and quality inspection. Upload a product image and get a PASS / REWORK / REVIEW / REJECT decision, defect overlays, a severity score, and a full audit trail.

> **Scope:** trained and validated on **MVTec AD `bottle`** images only. Other products or camera setups are not supported and will trigger an out-of-domain warning.

## How it works

```
Browser (Next.js, :3000) -> Backend (FastAPI + database, :8000) -> ML service (PyTorch, :8001)
```

Two models work together: **PatchCore** (learns what a normal bottle looks like and flags anything different) and **U-Net v2** (outlines the defect to give its area and position).

## Workflow

```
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
    |
    +--> REVIEW: manual review queue (confirm or override with a comment)
    +--> REJECT: alert
    |
    v
Audit log (every automatic and manual decision)
```

1. **Upload:** a user uploads one image or a batch, optionally with a known label for later comparison.
2. **Validate and preprocess:** the file is checked, then denoised and contrast-enhanced, and a quality report (blur, brightness, contrast, noise) is produced.
3. **Detect:** PatchCore scores the image. A high score means **FAIL**. The U-Net outlines the defect and gives its area and position.
4. **Score severity:** each defect gets a 0-100 score from its size, location and type.
5. **Decide:** the score and detection results give the final decision (see the table below). If only the U-Net flags an image, it goes to **REVIEW**. If neither flags it, it is **PASS**.
6. **Review:** engineers and supervisors confirm or override REVIEW cases, with a mandatory comment.
7. **Record:** every automatic and manual decision is saved in the audit log.

## Project structure

```
Vision-InspectAI/
├── backend/                         # FastAPI app (port 8000)
│   ├── alembic/                     # Database migrations (0001-0005)
│   ├── app/
│   │   ├── api/v1/endpoints/        # auth, health, inspections, products, users, quality
│   │   ├── core/                    # Settings (config.py)
│   │   ├── db/                      # Database session (PostgreSQL with SQLite fallback)
│   │   ├── models/                  # User, Product, Inspection, Defect, Report, audit log
│   │   ├── processing/              # OpenCV preprocessing and image quality metrics
│   │   ├── quality/                 # Severity scoring, decision engine, decision_config.yaml
│   │   ├── schemas/                 # Request/response schemas
│   │   └── main.py                  # App factory, CORS, static file serving
│   ├── scripts/                     # seed.py (demo users and sample data), camera simulator
│   ├── tests/                       # Unit tests (quality metrics, severity and decisions)
│   └── .env.example
├── frontend/                        # Next.js app (port 3000)
│   └── src/
│       ├── app/(dashboard)/         # dashboard, inspections, upload, test-check,
│       │                            # review-queue, admin/decision-config,
│       │                            # products, users, reports
│       └── components/              # Sidebar, Navbar, ProtectedRoute
├── ml/                              # Machine learning
│   ├── dataset/                     # Dataset discovery, split manifest builder, visual QA
│   ├── train/                       # U-Net v2 and PatchCore training, summary scripts
│   ├── inference_service/           # ML service (port 8001)
│   ├── manifests/                   # Train / validation / test split CSVs
│   ├── models/registry.json         # Model registry with checkpoint hashes
│   ├── outputs/bottle/              # Trained models, evaluation reports
│   ├── freeze_unet_v2.py            # Freezes the chosen U-Net checkpoint
│   ├── eval_bottle_test.py          # One-time held-out test evaluation
│   └── verify_phase5_e2e.py, verify_phase6_e2e.py   # End-to-end checks
├── data/                            # MVTec AD dataset (git-ignored)
├── uploads/                         # Uploaded and processed images (git-ignored)
├── start_inference_service.ps1      # Launches the ML service (also a .bat version)
├── docker-compose.yml               # PostgreSQL container
└── README.md
```

## Quick start (Windows PowerShell)

Run each step in its own terminal from the repository root.

**1. Database** (optional; the backend falls back to SQLite if PostgreSQL is not running)
```powershell
docker compose up -d
```

**2. ML service** (uses the GPU-enabled `.venv`)
```powershell
.\start_inference_service.ps1
```

**3. Backend**
```powershell
cd backend
python -m alembic upgrade head
python -m uvicorn app.main:app --reload --port 8000
```

**4. Frontend**
```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:3000. API docs are at http://localhost:8000/api/v1/docs.

## Demo accounts

| Role | Email | Password |
|---|---|---|
| Admin | admin@visioninspect.ai | Admin@123 |
| Supervisor | supervisor@visioninspect.ai | Super@123 |
| Quality Engineer | qe@visioninspect.ai | Engineer@123 |

These are for local demos only. Change them and the JWT secret before any deployment.

## Severity and decisions

Each detected defect gets a 0-100 severity score. By default (`guide_mode`) it combines **size** (40%), **location** (30%) and **defect type** (30%); model confidence is not part of severity. An optional `pdf_mode` adds a 20% confidence weight, following the original project spec. Weights, critical zones and type scores are configurable by an admin in [`decision_config.yaml`](backend/app/quality/decision_config.yaml).

| Severity | Action |
|---|---|
| Critical (80-100) | REJECT + alert |
| High (60-79) | REWORK |
| Medium (40-59) | REVIEW |
| Low (0-39) | PASS with note |

Borderline scores, model disagreement, unknown defect type, border-touching defects and out-of-domain images are always sent to the **review queue**. Every automatic decision and manual review is stored in an audit log.

The critical-zone map and defect-type scores are our own assumptions (MVTec AD defines neither), not validated factory values.

## Limitations

- One product category (`bottle`) from one public dataset.
- Defect type is not classified automatically; unlabeled defects go to manual review.
- Small validation and test sets (12 defective images each).
- MVTec AD is licensed for non-commercial use.

## Status

- [x] Authentication, roles, image upload, OpenCV preprocessing and quality reports
- [x] U-Net v2 and PatchCore trained, frozen and tested on `bottle`
- [x] ML inference service, website integration, batch test page
- [x] Severity scoring, decision engine, review queue, audit log
- [ ] Reports and analytics dashboard
- [ ] Docker deployment (backend, frontend, ML service) and cloud hosting
- [ ] More categories (`metal_nut`, `tile`)
