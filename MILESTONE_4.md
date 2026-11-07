# Milestone 4 (Weeks 7 & 8): Testing, Deployment & Documentation

**Project:** VisionInspect AI, a platform for manufacturing defect detection and quality inspection
**Branch:** `milestone-4`, built on top of milestones 1–3

---

## 1. Requirements from the brief and where each one is done

| # | Milestone 4 requirement | Status | Where |
|---|---|:-:|---|
| 1 | Validate defect detection accuracy and classification quality | ✅ | `backend/scripts/validate.py` → **[docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md)** (full MVTec test split, every metric in the brief) |
| 2 | Optimise computer vision models and inspection performance | ✅ | Batched inference and shared classifier features: **199 → 118 ms/image (1.7×)**, with results checked to be identical |
| 3 | Improve dashboard responsiveness and reporting quality | ✅ | SQL-aggregate batch summaries (**8 users: 947 → 163 ms**), loading pages only when opened (**landing JS 740 → 250 KB**), gzip, response-time headers, plus a **UI refresh**: light/dark theme, motion and interaction (section 7b) |
| 4 | Deploy the platform using Docker and cloud environments | ✅ **live on Azure + Vercel** | Production images, `docker-compose.prod.yml`, one-command **Azure** and **AWS** scripts, a VM installer, CI (see section 5) |
| 5 | Prepare technical documentation and a presentation | ✅ | `docs/TECHNICAL_DOCUMENTATION.md`, `USER_GUIDE.md`, `API_REFERENCE.md` (generated), `DEPLOYMENT.md`, `PERFORMANCE.md`, and a **15-slide deck** in `docs/presentation/` |
| 6 | Demonstrate the complete platform | ✅ script ready | **[docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)**: a 12-minute walkthrough with what to show and say at each step |

### Evaluation criteria for Milestone 4 (Week 8)

| Criterion | Status |
|---|:-:|
| Fully deployed frontend and backend | ✅ **Live:** frontend on Vercel at **https://visioninspect-five.vercel.app** (HTTPS), with `/api` proxied to the backend stack (PostgreSQL, FastAPI, Nginx) on an **Azure for Students** VM (India South Central, Standard_B2s) at http://172.198.69.245. All containers are healthy, and the readiness check shows 3 detectors and 3 classifiers loaded. |
| Model testing and validation completed | ✅ |
| Documentation and presentation prepared | ✅ |
| Successful end-to-end platform demonstration completed | ✅ Every flow was checked in the browser; the demo script is ready |

---

## 2. Model validation (the brief's "Performance Metrics")

`python scripts/validate.py` runs on all **1,725 MVTec AD test images** in about 3 minutes. Full report: [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md).

| Brief metric | Result |
|---|--:|
| Defect detection accuracy (pooled) | **84.3%** |
| Precision · Recall · F1 (mean of 15 categories) | 98.4% · 82.2% · 88.3% |
| **mAP** (mean average precision across 15 categories) | **98.9%** |
| Image AUROC · pixel AUROC | 96.7% · 97.4% |
| **Inspection automation rate** (flagged parts decided without review) | **86.6%** |
| **Defect identification accuracy** (real defects detected) | 79.7% |
| **False defect detection rate** | **3.2%** (15 of 467 good parts) |
| Defect type classification (5-fold CV, 72 types) | 82.7% |
| Real defects hit by a predicted region / regions that touch a real defect | 82.0% / 83.7% |
| Size calibration error, **held-out** (5-fold) | ×3.31 raw → **×1.55** |

The held-out size error (×1.55) replaces the in-sample figure from Milestone 3, so the calibration is confirmed on unseen data.

## 3. Optimisation (the brief's "System Performance")

Full report: [docs/PERFORMANCE.md](docs/PERFORMANCE.md), measured by `python scripts/benchmark.py` against the running server.

| Measure | Before | After | Change |
|---|--:|--:|---|
| Full inspection pipeline (900 px images) | 199 ms/img (5.0 img/s) | **118 ms/img (8.5 img/s)** | 8 images per CNN pass, the classifier reuses the detection features (one backbone pass instead of two), regions found at ≤256 px, faster heatmap PNG encoding |
| `/api/batches?limit=50`, 8 concurrent users | 947 ms p50, 8.5 req/s | **163 ms p50, 49 req/s** | 3 SQL aggregate queries instead of loading every image, prediction and assessment row |
| `/api/dashboard/stats` | 35.5 ms | **16.8 ms** | Same |
| Landing and login JavaScript | ~740 KB (205 KB gzip) | **~250 KB (78 KB gzip)** | `React.lazy` for each page, plus separate vendor chunks (react, charts, icons) |
| Dashboard p50 **while a batch is being inspected** | — | **61 ms** | Inspection runs in a background thread |
| Inspection speed with 4 operators using dashboards | — | **131 ms/img** | — |

**Typical API response times (p50):**

| Endpoint | p50 |
|---|--:|
| health | 4 ms |
| current user | 8 ms |
| batch detail | 18 ms |
| thumbnail | 12 ms |
| detection stats | 39 ms |
| defect analytics | 64 ms |
| production report | 80–120 ms |

Every optimisation has a test showing its results are identical to before: `test_batched_inference_matches_single` and `test_aggregate_batch_summaries_match_full_load`.

**A measurement pitfall I found and fixed:** the first benchmark showed about 2 s for *every* request, even `/health`. That was Windows resolving `localhost` to IPv6 `::1` first and waiting for it to time out. The benchmark and the Vite proxy now use `127.0.0.1`.

## 4. Testing

There are **125 automated tests**, all passing in about 25 s with no warnings and fully offline:

| File | Tests |
|---|--:|
| `test_auth.py` | 7 |
| `test_inspection.py` | 15 |
| `test_milestone2.py` | 12 |
| `test_milestone3.py` | 26 |
| `test_milestone4.py` | **65** |

The new ones cover:
- a **permission matrix**: all 30 protected endpoints × {no token, admin, engineer, supervisor}, with 60 parametrised cases
- rejection of an invalid token
- liveness and readiness checks and the `X-Response-Time` header
- **refusing to start in production with default secrets**
- batched inference giving the same results as single images
- aggregate batch summaries giving the same results as the full load

## 5. Deployment

| Piece | File |
|---|---|
| Backend image | `backend/Dockerfile`: Python 3.12 slim, **CPU-only PyTorch** (not the 2.5 GB CUDA wheel), **ResNet-18 weights built in** (no internet needed at runtime), non-root user, healthcheck |
| Frontend image | `frontend/Dockerfile` + `nginx.conf`: multi-stage build, then Nginx with an SPA fallback, `/api` proxy, gzip, long caching for hashed assets, security headers, 200 MB uploads |
| Production stack | `docker-compose.prod.yml`: PostgreSQL 16, backend and web on port 80, with persistent volumes and the models and dataset mounted. Required secrets come from `.env.production` (template `.env.production.example`). |
| Production safety | `ENVIRONMENT=production` makes the backend **refuse to start** with the default JWT secret or admin password |
| Any VM | `deploy/vm/setup.sh`: installs Docker, clones the repo, **generates random secrets**, builds, starts and waits for the health check |
| Azure | `deploy/azure/deploy.sh`: resource group, Ubuntu VM (B2ms, 8 GB), opens port 80, installs, uploads the models |
| AWS | `deploy/aws/deploy.sh`: security group, EC2 instance (t3.large) with user-data install, uploads the models |
| CI | `.github/workflows/ci.yml`: backend tests, frontend build and Docker image builds on every push and PR |
| Health | `GET /api/health` (liveness) and `GET /api/health/ready` (database, storage, number of detectors and classifiers) |

**What's left for you, since it needs your accounts:**
1. **Cloud go-live:** run `az login` (it opens a browser), then `bash deploy/azure/deploy.sh`. Or `aws configure`, then `KEY_NAME=… bash deploy/aws/deploy.sh`. That's about US$2/day while the VM runs; `deploy.sh` prints how to stop it.
2. **Local Docker test** (optional): start Docker Desktop, then run `docker compose -f docker-compose.prod.yml --env-file .env.production up -d --build`. I didn't do this, because the Docker engine isn't running and the laptop has about 1 GB of free RAM.
3. **CI:** the workflow runs automatically on this push. Check the repository's **Actions** tab.

## 6. Documentation

| Document | Contents |
|---|---|
| [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md) | Overview, architecture, the ML pipeline (detection, classification, severity, SPC), data model, security, testing, design decisions, limitations |
| [docs/USER_GUIDE.md](docs/USER_GUIDE.md) | Each page for each role, the decision rules, the meaning of each alert, keyboard shortcuts |
| [docs/API_REFERENCE.md](docs/API_REFERENCE.md) | All 39 endpoints with access rules, **generated from the code** (`scripts/gen_api_docs.py`) |
| [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md) | Model metrics, overall and per category, plus method and limitations (generated) |
| [docs/PERFORMANCE.md](docs/PERFORMANCE.md) | Speed, latency, concurrency and bundle size (generated) |
| [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) | Docker, Azure, AWS, VM, configuration, operations, CI, scaling |
| [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) | A 12-minute demo: what to click and what to say |
| [docs/postman/](docs/postman/) | A **Postman collection** of all 39 endpoints, with auto-login, plus local and live environments (generated by `scripts/gen_postman.py`) |
| [docs/presentation/VisionInspect_AI_Presentation.html](docs/presentation/VisionInspect_AI_Presentation.html) | **A 15-slide presentation.** Open it in a browser: ← → to move, **F** for fullscreen, **Ctrl+P** to save as PDF. Replace the `[Your name]` placeholders first. |

## 6b. Tech stack choices compared with the brief

The brief's tool list, what the platform uses, and why. Evaluators often ask about this.

| Brief lists | What we used | Why |
|---|---|---|
| Python, **FastAPI**, React.js / Next.js, **Tailwind**, **JWT**, **OpenCV**, **NumPy**, **Docker & Compose**, **Git + GitHub**, VS Code, **AWS / Azure** | ✅ Used as listed. The frontend is **React + Vite**: the brief says "React.js **/** Next.js", and a single-page app needs no server rendering. Cloud is **Azure**. | — |
| **TensorFlow** *and* **PyTorch** | **PyTorch** only | The brief lists both. One framework keeps the Docker image and memory small (it runs on a 4 GB server), and torchvision provides the pretrained ResNet-18 that PatchCore needs. |
| **CNN models** | **ResNet-18** CNN as the feature extractor for detection *and* classification | ✅ CNN-based, as asked |
| **YOLO** (object detection) | **PatchCore** anomaly detection, plus **defect boxes** taken from its heatmap | YOLO is *supervised*: it needs thousands of images with labelled boxes. MVTec AD's training split, like a real production line, has **only good parts**. PatchCore learns from good parts alone and still **finds and outlines** defects: 82% of real defects are hit by a predicted box, and pixel AUROC is 97.4%. Adding YOLO later, trained on boxes taken from the MVTec masks, is listed as future work. |
| **Defect segmentation models** | PatchCore **pixel-level anomaly maps**, shown over the ground-truth masks | Pixel AUROC is **97.4%** (the brief's segmentation requirement, without a separately trained network) |
| **Scikit-learn** | AUROC, average precision, cross-validation and the classifier written with **NumPy and PyTorch** | Fewer dependencies (pip downloads kept stalling on this network). Every metric has unit tests against known values. |
| **Pandas** | Python `csv` and NumPy | Reports are small, so a dataframe library wasn't needed |
| **PostgreSQL** + **MongoDB** | **PostgreSQL** in production, **SQLite** in development. Semi-structured data (defect regions, features, top-3 types) goes in **JSON columns**. | One relational database covers both kinds of data. A second database would add running cost without any benefit at this scale. |
| **Image augmentation pipeline** | Line-camera **simulation** that adds lighting gain and sensor noise | PatchCore's memory bank doesn't need training-time augmentation. The perturbations stress-test the detector the way a real camera would. |
| **Postman** | **Postman collection** (`docs/postman/`, all 39 endpoints, auto-login) **plus** Swagger UI at `/docs` and 125 pytest tests | ✅ |
| Optional logging & monitoring | `X-Response-Time` on every response, a slow-request log, health and readiness endpoints | ✅ |

## 7. Other changes
- Backend version **1.0.0**, with an OpenAPI description, gzip, `X-Response-Time` on every response, a slow-request log, and errors that never leak stack traces
- `scripts/validate.py`, `scripts/benchmark.py` and `scripts/gen_api_docs.py` regenerate the reports, so the docs can't drift from reality
- The Vite dev proxy uses `127.0.0.1` (avoids the Windows IPv6 delay)

## 7b. UI refresh: light mode, motion and interaction

Added after the milestone review, on the `ui-refresh` branch, then merged into `main`.

| Area | What changed |
|---|---|
| **Light / dark theme** | Every colour is now a CSS variable. Light mode mirrors each Tailwind shade (300 ↔ 700…), so existing classes keep their contrast without rewriting pages (`palette.generated.css`). The **theme toggle** sits in the header, landing page and login page, or press **T**. It spreads the new theme out from the click point (View Transitions API), follows the OS setting until you choose, and is applied before first paint, so there's no flash. |
| **Stays dark on purpose** | The image viewer, line-camera feed, review-queue images and landing hero (`data-theme="dark"` scopes), like photo and video tools |
| **Charts** | Recharts reads theme colours from `useChartTheme()`, because SVG attributes can't use CSS variables. The gauge and sparkline use CSS variables, so they also follow local dark scopes. |
| **Motion** | Pages fade in and a thin progress bar runs across the top on navigation. Soft background glows drift slowly. Cards have a cursor-following spotlight and glowing edge, and lift on hover. The sun/moon icon spins in. |
| **Landing page** | Animated gradient headline, floating hero that tilts toward the cursor, scroll-reveal sections, a **results band that counts up** to the validated numbers, a scrolling strip of the 15 products, and a glowing call-to-action |
| **Interactive severity calculator** | Four sliders and presets (including the brief's worked example). The score ring, level and decision update live, using the same formula as `services/severity.py`, with the confidence < 70 → REVIEW rule. |
| **Keyboard** | **?** opens a shortcuts overlay. **G** then a letter jumps to a page: D dashboard, B batches, A analytics, R review, M monitor, P production, U upload, C camera. |
| **Delight** | A confetti burst when the last part in the review queue is signed off |

**Accessibility, measured not assumed:**
- Light-mode text contrast was computed from the real palette values:
  - headings 16.8:1
  - body text 9.7:1
  - secondary text 7.1:1
  - chips 5.2–6.3:1
  - button text 5.0:1
- The first pass failed for the pass, warn and fail colours (3.0–3.5:1). They were deepened to emerald, amber and rose 700, and now reach **4.7–5.9:1**, meeting WCAG AA.
- `prefers-reduced-motion` turns off every animation.

**Checked in Chrome, in both themes:**
- All 15 console pages: **no console errors and no failed requests**
- Theme switch, results counters, calculator (the "Unsure model" preset gives 59.4 Medium → REVIEW), image viewer and shortcuts overlay

That check found one real bug. The page-entrance animation left a `transform`/`filter` on `<main>` after it finished. In CSS that makes `<main>` the anchor box for `position: fixed` children, so the **image viewer and drawers were confined to the content area**, and lazy images never loaded. Entrance animations now use fill-mode `backwards`, which looks identical but leaves no styles behind.

**Files:**
- `frontend/src/theme.jsx`, `effects.js`, `palette.generated.css`
- `components/ThemeToggle.jsx`, `RouteProgress.jsx`, `ShortcutsOverlay.jsx`
- `tailwind.config.js` and `index.css` (variable-based palette, motion keyframes)
- `main.jsx`, `AppShell.jsx`, `Landing.jsx`, `Login.jsx`
- chart pages switched to `useChartTheme`

## 8. Files
```
backend/app/main.py                    health/ready, timing middleware, gzip, production safety, v1.0.0
backend/app/core/config.py             environment + check_production_safety
backend/app/ml/patchcore.py            score_patches / predict_many (batched), faster localisation
backend/app/ml/classifier.py           describe_scored (reuses detection features)
backend/app/ml/service.py              classify(scored=…)
backend/app/services/inspection.py     chunked batch inspection
backend/app/services/quality.py        disposition_from_counts
backend/app/routers/batches.py         batch_summaries (SQL aggregates)
backend/app/routers/dashboard.py       uses batch_summaries
backend/scripts/validate.py, benchmark.py, gen_api_docs.py
backend/tests/test_milestone4.py       65 tests
backend/Dockerfile, frontend/Dockerfile, frontend/nginx.conf
docker-compose.prod.yml, .env.production.example
deploy/vm/setup.sh, deploy/azure/deploy.sh, deploy/aws/deploy.sh
.github/workflows/ci.yml
frontend/src/App.jsx (lazy routes), frontend/vite.config.js (vendor chunks, 127.0.0.1 proxy)
docs/TECHNICAL_DOCUMENTATION.md, USER_GUIDE.md, API_REFERENCE.md, VALIDATION_REPORT.md, PERFORMANCE.md, DEPLOYMENT.md, DEMO_SCRIPT.md
docs/presentation/VisionInspect_AI_Presentation.html
backend/models/validation.json, benchmark.json
```

## 9. After this milestone
All milestone branches were merged into **`main`**, which is now the default branch. The UI refresh was merged afterwards, and its branch deleted. The deploy scripts default to `BRANCH=main`.
