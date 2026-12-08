# VisionInspect AI — Phase 5G Docker & Infrastructure Integration Documentation & Report

> **Security & Operational Disclosure:**
> - This Docker Compose stack provides a **local / internal containerized integration environment only**.
> - **Authentication / RBAC & Multi-Tenant Authorization:** NOT implemented on backend or frontend. Do **not** expose any service port or host reverse proxy to untrusted networks or the public internet.
> - **QC Policy Status:** Shipped policies under `configs/quality/` remain unconfigured (`policy_configured: false`), causing real inspections to return `UNDECIDED` (`QC_POLICY_UNCONFIGURED`) until organizational tolerances are supplied.

---

## 1. Executive Summary

- **Phase 5G / 5G.2 Overall Status:** **PASS WITH NON-BLOCKING FINDINGS** (Phase 5G.2 runtime recovery and live PostgreSQL 16 + Alembic + multi-container integration **PASSED** after Docker Desktop storage relocation to `D:\Docker-Data\DockerDesktopWSL` and adding two missing read-only mounts for U-Net validation reports and offline ResNet18 backbone cache).
- **Verified in Phase 5G.2 (`visioninspect-5g-verify`):**
  - Isolated ports `127.0.0.1:55432` (PostgreSQL 16.16), `127.0.0.1:18000` (FastAPI backend), and `127.0.0.1:15173` (Nginx frontend), with unrelated LMS containers (`lms-backend-api-1`, `lms-backend-db-1`) and `lms-backend_postgres_data` completely untouched.
  - `migrate-1` applied `alembic upgrade head` (`001_initial_schema`) cleanly (`Exited (0)`), creating all 5 tables (`alembic_version`, `artifact_metadata`, `inspections`, `model_executions`, `qc_decisions`), 22 indexes, and 60 constraints.
  - `GET /health` (`200`), `GET /ready` (`200 ready`, `database: ok`, `model_registry: ok`, `verified_categories: 3`), `GET /models` (`200` with CORS), and frontend `GET /` + `/healthz` (`200`, JS bundle embedding `http://localhost:18000`).
  - Controlled `bottle` validation dual-mode smoke inspection (`05659566-6b33-4365-83b2-9a0a78442b55`) reached `COMPLETED` (`UNDECIDED` under unconfigured policy), persisting `1` inspection, `2` `SUCCEEDED` executions, `1` QC decision, and `6` artifacts in PostgreSQL, with PNG overlay SHA-256 integrity (`4bc5999392e6525d...`) and `AsyncUnitOfWork` rollback + `DatabaseManager.dispose()` verified.
- **Non-Blocking Findings:** See Section 14 (host ResNet18 offline cache prerequisite, 9P bind-mount `/models` SHA hashing latency, unconfigured QC policies, deferred shutdown command per Phase 5G.2 Phase 5, and absent auth/RBAC).

---

## 2. Repository & Infrastructure Audit

- **Authorized Branch:** `shrikrishna-chavan`
- **Existing Infrastructure Findings:**
  - `requirements.txt` pins `torch==2.13.0`, `torchvision==0.28.0`, `fastapi==0.115.6`, `uvicorn==0.34.0`, `SQLAlchemy==2.0.51`, `alembic==1.20.1`, and `asyncpg==0.32.0`. Notice `alembic` and `asyncpg` were not installed in the host Windows Python environment, whereas clean `python:3.11-slim` dependency resolution confirmed all pins + transitive `greenlet-3.5.6`, `torch-2.13.0+cpu`, and `torchvision-0.28.0+cpu` resolve cleanly using `--extra-index-url https://download.pytorch.org/whl/cpu`.
  - Alembic already provides `alembic.ini`, async `alembic/env.py` reading `Settings.DATABASE_URL`, and `alembic/versions/001_initial_schema.py` defining `inspections`, `model_executions`, `qc_decisions`, and `artifact_metadata`.
  - Existing backend had no `/health` or `/ready` endpoints and only drained `InferenceWorkerManager` threads on shutdown without draining postprocessing/persistence request scopes prior to `DatabaseManager.dispose()`.

---

## 3. Files Created & Modified

### Files Created
| File | Purpose |
|---|---|
| `Dockerfile` | Production-oriented non-root Python 3.11 CPU backend + Alembic image. |
| `.dockerignore` | Excludes `.git/`, datasets, notebooks, `artifacts/`, `frontend/`, caches, and `.env` secrets from backend build context. |
| `frontend/Dockerfile` | Multi-stage `node:20-alpine` Vite build + non-root `nginxinc/nginx-unprivileged:1.27-alpine` runtime. |
| `frontend/.dockerignore` | Excludes `node_modules/`, `dist/`, `.vite/`, coverage, and `.env` secrets from frontend build context. |
| `frontend/nginx.conf` | SPA fallback (`try_files`), immutable `/assets/` cache, security headers, and `/healthz` endpoint on port `8080`. |
| `docker-compose.yml` | Local Compose stack orchestrating `postgres`, one-shot `migrate`, `backend`, and `frontend`. |
| `.env.example` | Safe placeholder environment manifest covering database, ML, API, CORS, lifecycle, and frontend URL variables. |
| `src/api/schemas/health.py` | Strict Pydantic v2 response models for `/health` and `/ready`. |
| `src/api/routes/health.py` | Liveness (`GET /health`) and readiness (`GET /ready`) routes checking DB `SELECT 1`, registry verification, and shutdown state without leaking secrets. |
| `tests/test_api_health_and_lifecycle.py` | Tests for `/health`, `/ready`, secret-safe `503` responses, and `InFlightRequestTracker` drain behavior. |
| `docs/infrastructure/visioninspect_docker_and_deployment.md` | Phase 5G infrastructure guide and execution report. |

### Files Modified
| File | Reason |
|---|---|
| `src/api/worker_manager.py` | Added `InFlightRequestTracker` to track active inspection persistence scopes. |
| `src/api/lifespan.py` | Added startup rollback cleanup, `require_database` state on `AppContainer`, and request-drain wait before `db_manager.dispose()`. |
| `src/api/dependencies.py` | Injected `container.request_tracker` into `InspectionApplicationService`. |
| `src/api/services/inspection_service.py` | Wrapped `create_inspection` persistence/inference execution inside `self._request_tracker.track()`. |
| `src/api/routes/__init__.py` | Exported `health_router`. |
| `src/api/app.py` | Registered `health_router`. |

---

## 4. Docker Service Topology & Architecture

```text
Browser (Host http://localhost:5173)
   ├── GET /          ──▶ [frontend: nginxinc/nginx-unprivileged:1.27-alpine] (127.0.0.1:5173 -> 8080)
   └── API /fetch     ──▶ [backend: python:3.11-slim + uvicorn]             (127.0.0.1:8000 -> 8000)
                             │   ├── ro bind: ./artifacts/models -> /app/artifacts/models
                             │   └── rw vol : inspection_artifacts -> /app/artifacts/inspections
                             ├──▶ [migrate: alembic upgrade head] (depends on postgres healthy)
                             └──▶ [postgres: postgres:16-alpine]            (127.0.0.1:5432 -> 5432, vol: postgres_data)
```

- **Host Binding:** All published ports bind explicitly to `127.0.0.1` (`127.0.0.1:${POSTGRES_PORT:-5432}:5432`, `127.0.0.1:${BACKEND_PORT:-8000}:8000`, `127.0.0.1:${FRONTEND_PORT:-5173}:8080`). No host networking or privileged mode is used.
- **Persistent Volumes:**
  - `postgres_data`: stores PostgreSQL 16 database files across restarts.
  - `inspection_artifacts`: persists uploaded and generated inspection visual artifacts across container restarts.
  - `./artifacts/models:/app/artifacts/models:ro`: mounts verified host Protocol B checkpoints read-only without copying large `.pt` files into image layers.

---

## 5. Dependency Verification

- **`requirements.txt` Dry-Run Resolution (`python:3.11-slim`):**
  - Command: `docker run --rm -v ".../requirements.txt:/tmp/requirements.txt:ro" python:3.11-slim sh -c "pip install --no-cache-dir --dry-run --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/requirements.txt"`
  - Result: **Succeeded (exit code 0)** without modifying `requirements.txt`. Resolved `torch-2.13.0+cpu`, `torchvision-0.28.0+cpu`, `numpy-2.4.6`, `scipy-1.17.1`, `scikit-learn-1.9.0`, `pillow-10.4.0`, `opencv-python-headless-5.0.0.93`, `PyYAML-6.0.3`, `fastapi-0.115.6`, `uvicorn-0.34.0`, `pydantic-2.12.5`, `pydantic-settings-2.12.0`, `python-multipart-0.0.32`, `SQLAlchemy-2.0.51`, `alembic-1.20.1`, `asyncpg-0.32.0`, `greenlet-3.5.6`, `pytest-9.0.2`, `httpx-0.28.1`.
- **Frontend (`frontend/package-lock.json`):** Reproducible `npm ci` + `npm run build` executed inside multi-stage `node:20-alpine` Docker build and locally (`vitest`, `eslint`, `tsc -b`).

---

## 6. Environment Variables & Frontend API Configuration

Copy `.env.example` to `.env` before running Docker Compose and replace `CHANGE_ME_LOCAL_DEV_ONLY` with a local password (`POSTGRES_PASSWORD` is intentionally required by `docker-compose.yml` so missing credentials fail immediately).

| Variable | Default / Template Value | Usage |
|---|---|---|
| `APP_ENV` / `DEBUG` / `LOG_LEVEL` | `development` / `false` / `INFO` | Runtime mode and structured JSON logging level. |
| `POSTGRES_DB` / `POSTGRES_USER` | `visioninspect` | PostgreSQL container database and role. |
| `POSTGRES_PASSWORD` | `CHANGE_ME_LOCAL_DEV_ONLY` | Required password placeholder (never bake real secrets). |
| `POSTGRES_PORT` | `5432` | Host loopback bind port (`127.0.0.1:${POSTGRES_PORT}`). |
| `BACKEND_PORT` / `FRONTEND_PORT` | `8000` / `5173` | Optional host loopback ports (`docker-compose.yml` defaults). |
| `DATABASE_URL` | `postgresql+asyncpg://...` | Host-mode Alembic / Uvicorn async DSN; Compose constructs internal `@postgres:5432` DSN automatically. |
| `MODEL_ARTIFACT_ROOT` | `/app/artifacts/models` | Read-only mounted checkpoint root inside container. |
| `ARTIFACT_STORE_ROOT` | `/app/artifacts/inspections` | Persistent inspection artifact store inside container. |
| `QUALITY_POLICY_DIR` | `/app/configs/quality` | Quality control YAML directory. |
| `PATCHCORE_PROTOCOL` / `ML_DEVICE` | `protocol_b` / `cpu` | Active PatchCore protocol and PyTorch inference device. |
| `INFERENCE_TIMEOUT_SEC` | `15.0` | Per-request synchronous inference SLA timeout. |
| `SHUTDOWN_GRACE_PERIOD_SEC` | `30.0` | Worker and request drain timeout prior to DB disposal (`stop_grace_period: 35s`). |
| `MAX_CONCURRENT_INFERENCES` / `MAX_UPLOAD_SIZE_MB` | `1` / `15` | Worker pool cap and max upload bytes limit. |
| `CORS_ALLOW_ORIGINS` | `["http://localhost:5173", ...]` | Allowed browser origins for FastAPI `CORSMiddleware`. |
| `VITE_API_BASE_URL` | `http://localhost:8000` | Build-time Vite argument telling the browser which host-accessible URL reaches the backend API (`backend:8000` inside Docker cannot be reached by the user's browser). |

---

## 7. Startup, Migration, Healthcheck & Troubleshooting Commands

### Local Development / Docker Compose Workflow

```powershell
# 1. Create local env file from template (do NOT commit .env)
Copy-Item .env.example .env
# Edit .env to set POSTGRES_PASSWORD

# 2. Validate rendered Compose configuration
docker compose config -q

# 3. Build backend, migrate, and frontend images
docker compose build

# 4. Start PostgreSQL, execute Alembic migrations (`alembic upgrade head`), start backend & frontend
docker compose up -d --wait

# 5. Inspect service health & Alembic migration version
docker compose ps
docker compose exec backend alembic current

# 6. Tail logs cleanly
docker compose logs -f backend
docker compose logs -f postgres

# 7. Graceful shutdown (PRESERVES volumes & data)
docker compose down
```

### Health & Readiness Endpoints
- **`GET /health` (Liveness):** Always returns HTTP `200` (`{"status":"ok"}`) when FastAPI is running, independent of PostgreSQL or model verification state.
- **`GET /ready` (Readiness):** Returns HTTP `200` only when `is_ready=True`, `shutting_down=False`, all registered categories verify in `ModelRegistry`, and PostgreSQL `SELECT 1` succeeds (when configured or `require_database=True`); otherwise returns HTTP `503` without exposing DSNs, credentials, paths, or tracebacks.
- **Container Healthchecks:**
  - `postgres`: `pg_isready` (`5s` interval)
  - `backend`: `GET http://127.0.0.1:8000/ready` via stdlib `urllib.request` (`15s` interval, `25s` start period)
  - `frontend`: `wget -qO- http://127.0.0.1:8080/healthz` (`15s` interval)

### Troubleshooting
- **Docker Desktop fails to start (`500 Internal Server Error` or `open //./pipe/dockerDesktopLinuxEngine`):** Restart Docker Desktop via the Windows Docker Desktop app (`docker desktop stop` then `docker desktop start`), verify WSL2 Linux kernel health (`wsl -l -v`), and re-run `docker compose up -d --wait`.
- **Host port `5432` already occupied (e.g., host PostgreSQL running):** Set `POSTGRES_PORT=55432` in `.env` (internal `postgres:5432` stays unchanged inside Docker).
- **Frontend API calls blocked or browser shows `API Unreachable`:** Ensure `VITE_API_BASE_URL` matches `127.0.0.1:${BACKEND_PORT}` and that the browser origin is included in `CORS_ALLOW_ORIGINS` before building frontend.

---

## 8. Lifecycle & PostgreSQL Verification Status

- **Lifecycle Hardening Verified Locally (Unit + ASGI):**
  - `InFlightRequestTracker` ensures `AppContainer` waits for active postprocessing/persistence scopes to finish (`wait_for_drain`) after worker shutdown before `DatabaseManager.dispose()` runs.
  - Startup initialization cleanly disposes `DatabaseManager` and shuts down `InferenceWorkerManager` if startup fails mid-initialization.
  - `test_liveness_and_readiness_endpoints_with_and_without_db` verifies secret-free `503` responses when DB `SELECT 1` fails.
- **Live PostgreSQL & Container Verification (PASSED in Phase 5G.2):**
  - Verified against real `PostgreSQL 16.16 on x86_64-pc-linux-musl` (`127.0.0.1:55432->5432/tcp`) using project `visioninspect-5g-verify`.
  - `alembic upgrade head` (`001_initial_schema`) completed with exit code `0`, creating 5 tables, 22 indexes, and 60 constraints (PK, FK, UNIQUE, CHECK).
  - Controlled `bottle` validation inspection persisted `1` inspection (`COMPLETED`), `2` model executions (`SUCCEEDED`), `1` QC decision (`UNDECIDED`), and `6` artifact rows; direct `asyncpg` `AsyncUnitOfWork` rollback and `DatabaseManager.dispose()` passed inside `backend-1`.

---

## 9. Test & Build Results Executed After Final Edits

| Suite / Check | Result | Scope & Environment |
|---|---|---|
| `python -m pytest tests/test_api_health_and_lifecycle.py tests/test_api_app_and_models.py tests/test_api_inspections.py tests/test_api_analytics.py tests/test_api_inference_concurrency.py tests/test_runtime_config.py tests/test_model_registry.py tests/test_inference_runners.py tests/test_inference_dispatcher.py tests/test_postprocessing.py tests/test_qc_models.py tests/test_qc_rules.py tests/test_qc_decision_engine.py tests/test_qc_fail_safe.py tests/test_database_config_and_orm.py tests/test_repositories_and_uow.py tests/test_artifact_storage.py -v` | **76 passed in 104.93s** | Python 3.11 Windows host; API/DB persistence paths use SQLite in-memory async adapter; real validation image smoke test runs in `test_inference_runners.py`. |
| `cd frontend && npm run typecheck && npm run lint && npm test && npm run build` | **Passed** (`tsc -b`: 0 errors; `eslint`: 0 warnings; `vitest`: 6 files / 16 tests passed; `vite build`: built in 5.94s) | Frontend unit/component tests use controlled Vitest mocks. |
| `pip install --dry-run` in `python:3.11-slim` Docker container | **Passed** | Executed prior to Docker Desktop daemon hang; verified full `requirements.txt` resolution. |
| `docker compose --env-file ... build` | **Passed** (`backend`, `migrate`, `frontend` built) | Executed prior to `postgres:16-alpine` download reset & host restart. |
| `docker compose --env-file ... config -q` | **Passed (`exit 0`)** | Verified static Compose YAML integrity cleanly without daemon. |
| Live PostgreSQL + Compose runtime (`postgres`, `migrate`, `backend`, `frontend`, live smoke) | **PASSED (Phase 5G.2)** | Verified on isolated `visioninspect-5g-verify` stack (`PostgreSQL 16.16`, `001_initial_schema`, `bottle` dual smoke `COMPLETED`). |

---

## 10. Security Review

- Backend runs as non-root `visioninspect`; frontend runs on `nginxinc/nginx-unprivileged:1.27-alpine` (`8080`).
- `.dockerignore` and `frontend/.dockerignore` prevent `.env`, `.git/`, datasets, notebooks, and local `.pt` weights from entering image layers.
- `.env.example` contains placeholder credentials only; `docker-compose.yml` requires explicit `POSTGRES_PASSWORD`.
- Host ports bind only to `127.0.0.1`.
- **Residual Public Deployment Blocker:** Authentication, RBAC, TLS termination, and organizational QC policy approvals remain unimplemented; do not expose externally.

---

## 11. Protected Artifact SHA-256 Verification & Git Status

Verified unchanged on branch `shrikrishna-chavan` (zero commits, pushes, branch switches, or Protocol B test data reads):

- `requirements.txt`: `67515A462357057084FF4979FA94AEB5DAE5FE44EA97FBB8E54FE426EDDD7AAA`
- `notebooks/patchcore/01_patchcore_experiments.ipynb`: `6083C937DF7DF521765DE197605D1064BA1AAF4DAB71642556F930B8A9DFC34E`
- `artifacts/models/patchcore_protocol_b/patchcore_bottle.pt`: `B8AE67214233FE7BDB98ABEFB8765EEF55987866F8D44EF2D94DD9317277332D`
- `artifacts/models/patchcore_protocol_b/patchcore_metal_nut.pt`: `39193A2133BDAC197F65B7987BF22BA38B03822D22A3A04B0A5DA3BE30ABEE76`
- `artifacts/models/patchcore_protocol_b/patchcore_tile.pt`: `DB271EA9246B43AF621DF92D5024B11EF1DC2556815F48D1D7CE19E57F81A36A`
- `artifacts/models/unet/bottle/unet_bottle.pt`: `A88E685F99264FF32145D30191034675EA09D60AA7775A966C35172932845FF7`
- `artifacts/models/unet/metal_nut/unet_metal_nut.pt`: `13FE2029E39A07E11FA098C070B9DBA448D91C4D3AA8C165A7C3A9A13E89C551`
- `artifacts/models/unet/tile/unet_tile.pt`: `FA223A33286D2C2F972174EFD11271345DC0CCC86164784988BD414C9C5A3274`

---

## 12. Known Limitations & Recommended Next Step

1. **Operational Caveats Documented in Section 14:** Ensure `resnet18-f37072fd.pth` exists in the host PyTorch checkpoint cache before starting `backend`, and replace shipped unconfigured QC policies + add Authentication/RBAC prior to any multi-user deployment beyond Phase 5G.2.
2. **Phase 5G.2 Stack Lifecycle Note:** Per Phase 5G.2 Phase 5, the isolated `visioninspect-5g-verify` stack remains running cleanly after verification for user inspection (see Section 14.4 for the exact volume-preserving `down` command).

---

## 13. Phase 5G.1 — Runtime Recovery & Live PostgreSQL Verification Attempt

- **Preflight Result:** Passed initially (`Docker version 29.6.2`, `Docker Compose version v5.3.1`, `3.701 GiB` Docker VM RAM; `.env` absent; unrelated compose project `lms-backend` exited with existing volume `lms-backend_postgres_data`, untouched).
- **Isolated Env & Image Builds:**
  - `docker compose -p visioninspect-5g-verify --env-file verify_5g_1.env config -q` -> **Passed (exit 0)**
  - `docker compose -p visioninspect-5g-verify --env-file verify_5g_1.env build` -> **Passed** (`visioninspect-5g-verify-backend`, `visioninspect-5g-verify-migrate`, `visioninspect-5g-verify-frontend` built cleanly)
- **Container Creation Blocker (`up -d --wait --wait-timeout 240`):**
  - `postgres:16-alpine` pulled cleanly and isolated resources `visioninspect-5g-verify_default`, `visioninspect-5g-verify_postgres_data`, and `visioninspect-5g-verify_inspection_artifacts` were created.
  - Creating `visioninspect-5g-verify-postgres-1` and `visioninspect-5g-verify-migrate-1` failed inside Docker Desktop's containerd layer with:
    `Error response from daemon: commit failed: write /var/lib/desktop-containerd/daemon/io.containerd.snapshotter.v1.overlayfs/metadata.db: input/output error`
- **Host Diagnostic & Post-Restart State:**
  - Host disk check showed `C:` has only `3,141,775,360` bytes (`~2.93 GB`) free (vs `253,906,456,576` bytes / `~236.5 GB` free on `D:`).
  - Following a host environment restart, `docker info` reports `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine`.
  - Per safety constraints, no destructive Docker cleanup (`docker system prune`, `docker compose down -v`, or virtual disk relocation) was attempted.
- **Outcome:** Resolved by relocating Docker Desktop WSL2 storage to `D:\Docker-Data\DockerDesktopWSL`, re-pulling fresh `postgres:16-alpine`, and proceeding to Phase 5G.2 (Section 14).

---

## 14. Phase 5G.2 — Isolated Docker Runtime Recovery & PostgreSQL Verification Report

### 14.1 Pre-Flight Audit & Isolation Validation
- **Branch & Env:** `shrikrishna-chavan`; `.env` present and ignored by `.gitignore`; Docker Desktop storage confirmed at `D:\Docker-Data\DockerDesktopWSL` (`C:` `9.92 GB` free, `D:` `228.24 GB` free); Docker Engine `29.6.2`, Docker Compose `v5.3.1`.
- **Unrelated LMS Stack (Preserved Untouched):** `lms-backend-api-1` (`0.0.0.0:3000->3000/tcp`), `lms-backend-db-1` (`0.0.0.0:5432->5432/tcp`, healthy), and volume `lms-backend_postgres_data`.
- **Isolated VisionInspect Resources (`-p visioninspect-5g-verify`):**
  - `postgres`: `127.0.0.1:55432->5432/tcp`, volume `visioninspect-5g-verify_postgres_data`.
  - `migrate`: `alembic upgrade head` (`depends_on: postgres service_healthy`).
  - `backend`: `127.0.0.1:18000->8000/tcp`, volume `visioninspect-5g-verify_inspection_artifacts`, read-only binds for models, U-Net reports, and Torch hub checkpoints (`depends_on: postgres healthy, migrate completed`).
  - `frontend`: `127.0.0.1:15173->8080/tcp`, `VITE_API_BASE_URL=http://localhost:18000` (`depends_on: backend healthy`).

### 14.2 Issues Identified & Minimal Infrastructure Fixes Applied
1. **Corrupted `postgres:16-alpine` layer from prior `C:` I/O error:** Re-pulled clean `linux/amd64` layers via `docker pull --platform linux/amd64 postgres:16-alpine` (`sha256:5f667e716d3899b935aa34bea216fafc64aab6aa26636dae2db76881b526e614`) without removing existing images/volumes.
2. **Missing U-Net validation metrics mount:** `/ready` caught missing `/app/artifacts/reports/unet/*/validation_metrics.json`; fixed in `docker-compose.yml` + `Dockerfile` via read-only `./artifacts/reports/unet:/app/artifacts/reports/unet:ro`.
3. **Missing offline ResNet18 backbone cache mount:** First smoke run failed `PatchCoreRunner` cleanly into `PARTIAL_FAILURE` (`ModelInitializationError` for `/app/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth` due to offline governance); fixed via read-only `${TORCH_HUB_CHECKPOINTS_DIR:-${HOME:-${USERPROFILE}}/.cache/torch/hub/checkpoints}:/app/.cache/torch/hub/checkpoints:ro` in `docker-compose.yml`, `Dockerfile`, and `.env.example`.

### 14.3 Verification Results (Zero Secrets Exposed)
- **PostgreSQL & Alembic:** `PostgreSQL 16.16`, `001_initial_schema (head)`, 5 tables (`alembic_version`, `artifact_metadata`, `inspections`, `model_executions`, `qc_decisions`), 22 indexes, 60 constraints; `AsyncUnitOfWork` rollback (`PG_ROLLBACK_OK`) and `DatabaseManager.dispose()` (`PG_DISPOSE_OK`) verified.
- **Health & Frontend:** `/health` `200`, `/ready` `200` (`database: ok`, `model_registry: ok`, `verified_categories: 3`), `/models` `200` (`protocol_b`, `['bottle','metal_nut','tile']`, CORS allowed for `http://localhost:15173`), frontend `/` & `/healthz` `200` (compiled JS `/assets/index-P4eqm9CO.js` embeds `http://localhost:18000`).
- **Controlled `bottle` Smoke Test (`05659566-6b33-4365-83b2-9a0a78442b55`):** `POST /inspections` (`201`, `COMPLETED`, `UNDECIDED`), PostgreSQL counts `1|2|1|6`, `GET /inspections/{id}` (`200`), `GET /inspections/{id}/overlay?artifact_type=composite_visualization` (`200`, `image/png`, `527411` bytes, `X-Artifact-SHA256` `4bc5999392e6525d...`), `GET /analytics/overview` (`200`, `total_inspections: 2`).
- **Container & Volume Preservation:** All 3 VisionInspect services (`postgres`, `backend`, `frontend`) `Up (healthy)`, `migrate` `Exited (0)`, both LMS containers running untouched, and `lms-backend_postgres_data`, `visioninspect-5g-verify_postgres_data`, `visioninspect-5g-verify_inspection_artifacts` preserved.

### 14.4 Exact Commands Executed & Stop Command
- `docker compose -p visioninspect-5g-verify build` *(with non-secret env `POSTGRES_PORT=55432`, `BACKEND_PORT=18000`, `FRONTEND_PORT=15173`, `VITE_API_BASE_URL=http://localhost:18000`, `INFERENCE_TIMEOUT_SEC=30.0`)*
- `docker compose -p visioninspect-5g-verify up -d --wait postgres`
- `docker compose -p visioninspect-5g-verify up --abort-on-container-exit --exit-code-from migrate migrate`
- `docker compose -p visioninspect-5g-verify up -d --wait --wait-timeout 180 backend frontend`
- **To stop ONLY the isolated VisionInspect stack later (preserving volumes & leaving LMS untouched):**
  ```powershell
  docker compose -p visioninspect-5g-verify down
  ```

### 14.5 Non-Blocking Limitations & Final Verdict
1. Requires pre-cached `resnet18-f37072fd.pth` on the host (offline governance prevents container download).
2. `GET /models` latency (~2s in warm state, >5s cold) reflects SHA-256 reads across ~120 MB checkpoints over Windows-to-WSL2 bind mounts.
3. Shipped QC policies remain unconfigured (`UNDECIDED`), Auth/RBAC and paginated `GET /inspections` list remain deferred, and stack remains running per Phase 5G.2 Phase 5.
- **Final Verdict:** **PASS WITH NON-BLOCKING FINDINGS** (ready for user review before Phase 5H).

