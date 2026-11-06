# Milestone 4 (Weeks 7 & 8): Testing, Deployment & Documentation

**Project:** VisionInspect AI, a platform for manufacturing defect detection and quality inspection
**Branch:** `milestone-4`, built on top of milestones 1–3

---

## 1. Requirements from the brief and where each one is done

| # | Milestone 4 requirement | Status | Where |
|---|---|:-:|---|
| 1 | Validate defect detection accuracy and classification quality | ✅ | `backend/scripts/validate.py` → **[docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md)** (full MVTec test split, every metric in the brief) |
| 2 | Optimise computer vision models and inspection performance | ✅ | Batched inference and shared classifier features: **199 → 118 ms/image (1.7×)**, with results checked to be identical |
| 3 | Improve dashboard responsiveness and reporting quality | ✅ | SQL-aggregate batch summaries (**8 users: 947 → 163 ms**), loading pages only when opened (**landing JS 740 → 250 KB**), gzip, response-time headers |
| 4 | Deploy the platform using Docker and cloud environments | ✅ ready / ⏳ needs your cloud account | Production images, `docker-compose.prod.yml`, one-command **Azure** and **AWS** scripts, a VM installer, CI (see section 5) |
| 5 | Prepare technical documentation and a presentation | ✅ | `docs/TECHNICAL_DOCUMENTATION.md`, `USER_GUIDE.md`, `API_REFERENCE.md` (generated), `DEPLOYMENT.md`, `PERFORMANCE.md`, and a **15-slide deck** in `docs/presentation/` |
| 6 | Demonstrate the complete platform | ✅ script ready | **[docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md)**: a 12-minute walkthrough with what to show and say at each step |

### Evaluation criteria for Milestone 4 (Week 8)

| Criterion | Status |
|---|:-:|
| Fully deployed frontend and backend | ✅ Running locally (the dev stack plus a production build). The production Docker stack and cloud scripts are ready. **Cloud go-live needs `az login` or `aws configure` from you.** |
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
| [docs/presentation/VisionInspect_AI_Presentation.html](docs/presentation/VisionInspect_AI_Presentation.html) | **A 15-slide presentation.** Open it in a browser: ← → to move, **F** for fullscreen, **Ctrl+P** to save as PDF. Replace the `[Your name]` placeholders first. |

## 7. Other changes
- Backend version **1.0.0**, with an OpenAPI description, gzip, `X-Response-Time` on every response, a slow-request log, and errors that never leak stack traces
- `scripts/validate.py`, `scripts/benchmark.py` and `scripts/gen_api_docs.py` regenerate the reports, so the docs can't drift from reality
- The Vite dev proxy uses `127.0.0.1` (avoids the Windows IPv6 delay)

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
As planned, all milestone branches get merged into **`main`**, which becomes the default branch. The deploy scripts default to `BRANCH=main`.
