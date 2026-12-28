# VisionInspect AI: Technical Documentation

**An AI-powered manufacturing defect detection and quality inspection platform.** Built for the Infosys Springboard internship over four milestones (8 weeks).

| Document | Contents |
|---|---|
| This file | System overview, architecture, the ML pipeline, data model, design decisions |
| [USER_GUIDE.md](USER_GUIDE.md) | How to use each page, for each role |
| [API_REFERENCE.md](API_REFERENCE.md) | All 39 endpoints with access rules (generated from the code) |
| [VALIDATION_REPORT.md](VALIDATION_REPORT.md) | Model accuracy against every metric in the brief |
| [PERFORMANCE.md](PERFORMANCE.md) | Speed, response times and concurrency |
| [DEPLOYMENT.md](DEPLOYMENT.md) | Docker, Azure, AWS, CI and operations |
| [DEMO_SCRIPT.md](DEMO_SCRIPT.md) | A 12-minute script for the final demo |
| [architecture.md](architecture.md), [dataset.md](dataset.md) | Architecture diagram and database tables; MVTec AD setup |
| `MILESTONE_1–4.md` (repo root) | What each milestone delivered, with its evidence |

---

## 1. What it does

1. **Acquires** product images by upload, from a simulated line camera, or from the MVTec AD dataset, and **validates** each one: format, size, resolution, blank, blur and exposure.
2. **Processes** images: noise removal, contrast enhancement, sharpening, and extracting 9 measurable features.
3. **Detects** defects with **PatchCore** anomaly detection, which is trained on defect-free parts only. It produces a score, a heatmap and defect boxes.
4. **Classifies** each defect into one of 73 types and **scores its severity** with the brief's framework (size 30%, location 25%, type 25%, confidence 20%).
5. **Decides** PASS, ACCEPT, REVIEW, REWORK or REJECT. Low-confidence parts go to a **human review queue**, and each lot gets a **disposition** compared with the AQL.
6. **Reports and monitors:** inspection reports for each lot, production and quality reports, defect analytics, and **statistical process control** with trend alerts.

## 2. Architecture

```
┌──────────────────────── React 18 + Vite + Tailwind (16 pages, route-level code splitting) ────────────────────────┐
│ Landing · Login · Overview · Inspection Monitor · Batches · Batch viewer · Defect Analytics · Review Queue ·       │
│ Production Report · Image Quality · Upload · MVTec Dataset · Line Camera · Processing Lab · Models · Users       │
└───────────────────────────────────────────────┬────────────────────────────────────────────────────────────────────┘
                                                 │ REST /api, JWT bearer (Nginx in production)
┌────────────────────────────────────────────────▼───────────────────────────────────────────────────────────────────┐
│ FastAPI · 8 routers · role-based access (admin / quality engineer / supervisor) · gzip · X-Response-Time · health │
│                                                                                                                    │
│  ingest ─► validation ─► features          inspection worker (background threads, batched ×8)                     │
│                                              ├─ PatchCore detector   ml/patchcore.py   (ResNet-18 layer2+3, coreset)│
│                                              ├─ type classifier      ml/classifier.py  (softmax on shared features)│
│                                              ├─ severity             services/severity.py (brief's formula)         │
│                                              └─ QC decision          services/quality.py  (rules, review, lot)      │
│  analytics / SPC   services/analytics.py      reports   services/reports.py, routers/quality.py                    │
└──────────────┬───────────────────────────────────────────────┬─────────────────────────────────────────────────────┘
               │ SQLAlchemy 2                                   │ files
     PostgreSQL 16 (SQLite in dev)          storage/ (images, heatmaps, masks, thumbnails) · models/ (weights + metrics)
```

**Technology:**
- **Backend:** Python 3.12/3.13, FastAPI, SQLAlchemy, PyTorch 2.14 (CPU), torchvision, OpenCV and NumPy
- **Frontend:** React 18, React Router, Tailwind CSS, Recharts and lucide icons
  - **Theming:** light and dark mode through CSS variables (`palette.generated.css` mirrors Tailwind shades). `theme.jsx` handles the toggle (View Transitions circular reveal) and chart colours (`useChartTheme`). `data-theme="dark"` scopes keep image viewers dark. Text contrast is checked against WCAG AA.
  - **Motion:** route transitions, a progress bar, cursor spotlight, scroll-reveal, count-up numbers and 3D tilt (`effects.js`). Everything respects `prefers-reduced-motion`.
- **Infrastructure:** Docker, Nginx, PostgreSQL and GitHub Actions

## 3. The ML pipeline

### 3.1 Detection: PatchCore (Milestone 2)
- **Features:** ImageNet ResNet-18. Layer 2 (128 channels) and layer 3 (256 channels, upsampled) are combined into 384-dimensional descriptors over a 28×28 grid, with each patch averaged over its 3×3 neighbourhood.
- **Memory bank:** the patches from defect-free images go through greedy k-center coreset selection on a random 128-dimensional projection, keeping **2%** (about 1,600 patches).
- **Score:** each patch's distance to its nearest neighbour in the memory bank. Smoothing those distances (σ = 4) gives the **heatmap**, and the maximum gives the **image score**.
- **Thresholds with no defect labels:**
  - image threshold = mean + 3σ of the scores of good images held back from training
  - pixel threshold = 99.9th percentile of those images' heatmap pixels
- **Localisation:** pixels above the pixel threshold are cleaned up (morphological opening) and grouped into connected regions, which become boxes.
- **Normalised score:** 0–100, where 50 is the threshold.

### 3.2 Classification (Milestone 3)
- **Descriptor:** the mean of the 16 most anomalous patch features, the global mean, and 3 anomaly statistics. It's built from the **same features as detection** (Milestone 4), so there's no second CNN pass.
- **Model:** multinomial logistic regression (L2, L-BFGS). Its top probability is the type confidence.
- **Evaluation:** stratified 5-fold cross-validation, because MVTec has type labels only in its test split.

### 3.3 Severity and decision (Milestone 3)
- **Size:** the area of the defect regions, **calibrated against ground-truth masks**. The fit is log(true area) = a + b·log(predicted area) for each product, with a median-ratio fallback. The held-out error is ×1.55, down from ×3.31.
- **Location:** a critical-zone profile for each product (centre, periphery or uniform).
- **Type:** a seriousness table covering all 73 defect types.
- **Confidence:** √(detection certainty × type probability).
- **Severity** = 0.30·size + 0.25·location + 0.25·type + 0.20·confidence, which maps to Low / Medium / High / Critical.
- **Decisions:** Low → ACCEPT, Medium → REVIEW, High → REWORK, Critical → REJECT, and confidence < 70 → REVIEW.
- **Lot disposition** is judged against an AQL of 5%.

### 3.4 Trend monitoring (Milestone 3)
A p-chart of the nonconforming fraction per batch for each product line, with 3σ limits. Six rules raise alerts:
1. a point beyond 3σ
2. 2 of 3 points beyond 2σ
3. 7 points in a row above the centre line
4. 6 rising points
5. the **Mann–Kendall** trend test (p < 0.01), which catches gradual drift that the classic rules miss
6. a cluster of critical defects

## 4. Data model

| Table | Purpose |
|---|---|
| `users` | Accounts, bcrypt password hashes, roles, active flag |
| `batches` | One inspection lot: category, source (upload, camera or dataset), status |
| `inspection_images` | Stored image, validation result, quality metrics, features (JSON), ground-truth label and mask, inspection status |
| `defect_predictions` | Detector output: scores, threshold, verdict, regions (JSON), heatmap, inference time |
| `quality_assessments` | Type and top 3 types, the 4 sub-scores, severity, decision, review trail (who, when, note), final decision |

`db.add_missing_columns()` upgrades existing databases at startup (a forward-only migration).

## 5. Security

- **Authentication:** JWTs signed with HS256 that last 8 hours. Passwords are stored with **bcrypt**. Disabled accounts can't sign in.
- **Authorisation:** role checks in `core/deps.py` are applied to **every** endpoint. 60 parametrised tests check all 30 protected endpoints for all 3 roles, both with and without a token.
- **Production safety:** with `ENVIRONMENT=production`, the backend refuses to start if the JWT secret is the default or shorter than 32 characters, or if the admin password is the default.
- **Uploads:**
  - limited by file type, size (15 MB) and count (100)
  - decoded with OpenCV, so a non-image is rejected
  - stored under random names
  - deduplicated with SHA-256
- **No stack traces reach clients:** a middleware turns unhandled errors into a generic 500 and logs the details.
- **Nginx** adds `X-Content-Type-Options`, `X-Frame-Options` and `Referrer-Policy` headers.
- **Containers** run as a non-root user, and the model weights are built into the image, so the containers don't need internet access at runtime.

## 6. Testing

125 automated tests run in about 1 minute, fully offline, using a synthetic MVTec-style dataset and a random-weight backbone.

| File | Tests | Covers |
|---|--:|---|
| `test_auth.py` | 7 | Login, roles, disabled users, admin safeguards |
| `test_inspection.py` | 15 | Validation rules, upload, duplicates, dataset import, camera, thumbnails, dashboard, file clean-up on delete |
| `test_milestone2.py` | 12 | Preprocessing, metrics, PatchCore training and inference, heatmaps, reports |
| `test_milestone3.py` | 26 | The severity framework (including the brief's worked example), size calibration, decisions, lot disposition, classifier, review workflow, SPC rules, reports |
| `test_milestone4.py` | 65 | **The permission matrix (60)**, health and readiness, production safety, batched vs single inference giving identical results, and the aggregate batch list matching the full load |

Model accuracy is validated separately on the full MVTec test split by `scripts/validate.py` (see the validation report).

## 7. Key design decisions

| Decision | Why |
|---|---|
| Unsupervised anomaly detection (PatchCore) instead of a supervised detector such as YOLO | MVTec's training split, and real production lines, have **only good parts**. Defects are rare and unpredictable. PatchCore needs no defect labels and was state of the art on MVTec. |
| ResNet-18 backbone, CPU | Runs on an 8 GB laptop and a basic cloud VM at about 70 ms per image, with no GPU cost |
| Thresholds calibrated on good images only | Realistic, and keeps false alarms low (3.2%). The trade-off is recall on subtle defects, and it's documented. |
| Classifier on PatchCore features | No second network. The features are shared, which made inference 1.7× faster. |
| Confidence-gated human review | The system never guesses on uncertain parts. A person decides, and the decision is audited. |
| SQLite in development, PostgreSQL in production | The app runs with no setup, and production is robust |
| One Uvicorn worker plus background threads | Simple, and models stay cached in memory. A task queue is the path to scaling out (see DEPLOYMENT.md). |

## 8. Known limitations

- **Recall on subtle defects** (screw, grid, capsule, pill) is limited by the conservative, good-only threshold.
- **Logical defects** such as `cable_swap` are missed, because every patch looks normal on its own.
- The classifier was trained on MVTec's only labelled defects, which are in the test split. The reported accuracy is cross-validated, so it's honest, but live predictions on those same images are optimistic.
- **Location profiles** are engineering assumptions. A real plant would define critical zones from part drawings.
- Simulated production history (batches named `SIM ·`) is used to demonstrate trends. It isn't real factory data.
