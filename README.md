# VisionInspect AI

An AI-powered platform for manufacturing defect detection and quality inspection, built for the Infosys Springboard internship.

| Milestone | Weeks | Scope | Status |
|---|---|---|---|
| 1 | 1–2 | Architecture, auth and roles, image acquisition, MVTec AD integration, inspection dashboard | ✅ see [MILESTONE_1.md](MILESTONE_1.md) |
| 2 | 3–4 | Image preprocessing, quality reports, PatchCore defect detection, monitoring | ✅ see [MILESTONE_2.md](MILESTONE_2.md) |
| 3 | 5–6 | Defect classification, severity scoring, quality control, analytics & SPC | ✅ see [MILESTONE_3.md](MILESTONE_3.md) |
| 4 | 7–8 | Validation, optimisation, Docker & cloud deployment, CI, documentation, presentation | ✅ see [MILESTONE_4.md](MILESTONE_4.md) |

**Live demo:** https://visioninspect-five.vercel.app (frontend on Vercel, backend on Azure)

**The whole story in one page:** the problem, approach, tech stack, step-by-step journey, results and lessons are in **[me.md](me.md)**.

> The Azure backend is **switched off between demos** to save student credit. To bring it back, follow **[SETUP.md](SETUP.md)**.
>
> The plan for pushing this work to the mentor's repository, week by week before each evaluation (weeks 2, 4, 6 and 8), is in **[COMMIT.md](COMMIT.md)**.

## Results at a glance

| | |
|---|---|
| Detection mAP (15 MVTec AD categories) | **98.9%** |
| False defect detection rate | **3.2%** |
| Inspection automation rate | **86.6%** |
| Defect type classification (72 types, cross-validated) | 82.7% |
| Inspection speed (CPU, 900 px images) | 118 ms/image |
| Automated tests | 125 |

The details are in [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md) and [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

**Documentation:**
- [Technical documentation](docs/TECHNICAL_DOCUMENTATION.md)
- [User guide](docs/USER_GUIDE.md)
- [API reference](docs/API_REFERENCE.md)
- [Deployment](docs/DEPLOYMENT.md)
- [Demo script](docs/DEMO_SCRIPT.md)
- [Presentation](docs/presentation/VisionInspect_AI_Presentation.html)

## Deploy (production)

```bash
cp .env.production.example .env.production      # set real secrets
docker compose -f docker-compose.prod.yml --env-file .env.production up -d --build   # → http://localhost
# or to the cloud:  az login && bash deploy/azure/deploy.sh   ·   KEY_NAME=… bash deploy/aws/deploy.sh
```

## Run locally

**Backend** (Python 3.11 or newer):

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
python scripts/make_sample_dataset.py   # optional demo data until MVTec AD is downloaded
uvicorn app.main:app --reload
```

The API runs at http://localhost:8000, with interactive docs at http://localhost:8000/docs.
Local demo account: `user1@visioninspect.ai` / `User1@123` (shown in the app as **User One**). Change these with `FIRST_ADMIN_EMAIL` and `FIRST_ADMIN_PASSWORD` in `backend/.env`.

**Frontend** (Node 18 or newer):

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. Requests to `/api` are forwarded to the backend.

**Train the defect detection models** (needs the MVTec AD dataset in `data/`; about 1 minute per category on a CPU):

```bash
cd backend
python scripts/train_detector.py                # all 15 categories
python scripts/train_detector.py bottle screw   # or only some of them
python scripts/train_classifier.py              # defect-type classifiers (Milestone 3)
python scripts/simulate_production.py           # optional: simulated line history for trends/SPC
```

PyTorch (CPU) is listed in `requirements.txt`. The ImageNet ResNet-18 weights (45 MB) download automatically the first time you train.

**Tests:**

```bash
cd backend
pytest
```

**Docker (PostgreSQL + backend + frontend):**

```bash
docker compose up --build
```

## Project layout

```
backend/
  app/
    core/        config, JWT + bcrypt security, role-based access dependencies
    ml/          PatchCore model, evaluation metrics, training/registry service
    routers/     auth, users, batches, dataset (MVTec + camera), dashboard, detection, processing, quality
    services/    image_validation, ingest, mvtec, preprocessing, inspection, reports, thumbnails,
                 severity, quality, analytics
    models.py    SQLAlchemy schema
    schemas.py   Pydantic request/response models
  models/<category>/metrics.json   evaluation results (model.pt is git-ignored)
  scripts/      make_sample_dataset, train_detector, train_classifier, simulate_production,
                reassess, validate, benchmark, gen_api_docs
  tests/
frontend/src/
  pages/         Landing, Login, Dashboard, Monitor, Batches, BatchDetail, Reports, Upload, Dataset,
                 Camera, ProcessingLab, Models, Users, Analytics, ReviewQueue, ProductionReport, InspectionReport
  components/    shared UI (badges, stat cards, authenticated image loader)
docs/            technical docs, user guide, API reference, validation, performance, deployment,
                 demo script, presentation/
deploy/          vm/, azure/, aws/ one-command deployment scripts
.github/         CI workflow
```
