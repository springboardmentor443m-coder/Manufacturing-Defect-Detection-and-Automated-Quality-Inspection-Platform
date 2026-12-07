# VisionInspect AI — Phase 5E FastAPI Backend & API Integration Architecture

> **Current Authorization & Environment Disclosures:**
> - **Authentication / RBAC & Multi-Tenant Authorization:** NOT IMPLEMENTED in Phase 5E. All endpoints are currently unauthenticated prototype interfaces.
> - **PostgreSQL Runtime Status:** Tested against SQLAlchemy in-memory SQLite (`sqlite:///:memory:`) via async test session adapters; live PostgreSQL (`postgresql+asyncpg://`) server execution remains untested locally until Phase 5G.
> - **QC Policy Status:** Shipped category policies under `configs/quality/` remain `UNCONFIGURED` (`policy_configured: false`), causing real inspections to return `UNDECIDED` (`QC_POLICY_UNCONFIGURED`) until organizational tolerances are supplied.

---

## 1. Application Architecture (`src/api/`)

- `src/api/app.py` (`create_app`) & `src/api/main.py` (`app = create_app()`): Application factory and ASGI entrypoint. Importing `src.api.main` performs **zero** database connections, **zero** model weight loading, and **zero** filesystem directory creation.
- `src/api/lifespan.py` (`build_lifespan`, `AppContainer`): Manages explicit startup/shutdown for `Settings`, `ModelRegistry`, lazy `InferenceDispatcher`, `DefectPostProcessor`, `InspectionVisualizer`, `QCDecisionEngine`, `LocalFileArtifactStore`, isolated `InferenceWorkerManager(max_workers=MAX_CONCURRENT_INFERENCES)`, and optional `DatabaseManager`.
- `src/api/dependencies.py`: Request-scoped dependency providers reading `request.app.state.container`, supporting `app.dependency_overrides[...]` cleanly in automated tests.
- `src/api/middleware.py` (`RequestCorrelationMiddleware`, `configure_api_logging`): Validates inbound `X-Request-ID` headers (`^[A-Za-z0-9._\-]{8,64}$`) or generates UUIDv4 IDs, injects correlation context into structured JSON logs (never logging raw image bytes, DB passwords, or full client file paths), and echoes `X-Request-ID` on every response.
- `src/api/exceptions.py`: Maps domain, storage, DB, validation, and timeout errors to `ErrorResponse` (`error_code`, `message`, `request_id`, `details`).
- `src/api/services/` & `src/api/routes/`: Thin route handlers delegating business orchestration to `InspectionApplicationService`, `ArtifactRetrievalService`, `AnalyticsService`, and `ModelsCatalogService`.

---

## 2. Startup & Shutdown Lifecycle

1. **Startup:** Loads `Settings`, initializes structured logging, instantiates `ModelRegistry.from_settings`, verifies approved category manifests (`verify_category`), wires lazy `InferenceDispatcher` (`ML_DEVICE`), constructs `LocalFileArtifactStore.from_settings` without creating folders, initializes `DatabaseManager` when `DATABASE_URL` is configured (or raises `DatabaseNotConfiguredError` when `require_database=True`), and records `container.is_ready = True`.
2. **Shutdown:** Marks `container.is_ready = False`, calls `await container.worker_manager.shutdown(grace_period_sec=cfg.SHUTDOWN_GRACE_PERIOD_SEC)` to stop accepting submissions and wait up to the grace period for active inference workers, clears dispatcher caches only if all workers drained cleanly (skipping cache teardown if native workers are still running), and calls `await container.db_manager.dispose()` cleanly (logging disposal faults instead of suppressing them).

---

## 3. API Endpoints & Actual Schemas

### 3.1 `POST /inspections` (`201 Created` → `InspectionResponse`)
- **Request:** `multipart/form-data` with fields:
  - `image`: PNG/JPEG image upload (`<= MAX_UPLOAD_SIZE_MB`, default `15 MB`, `16 <= width,height <= 4096`, verified by actual Pillow decoding — not extension/MIME header alone)
  - `category`: `bottle` | `metal_nut` | `tile` (authoritative from `ModelRegistry.list_categories()`)
  - `model_mode`: `patchcore` | `unet` | `dual` (default `dual`)
- **Workflow:** Validates category/mode/registry SHA-256 → streams upload up to `MAX_UPLOAD_SIZE_MB` → decodes & verifies image headers/pixels → computes SHA-256 & sanitizes basename → stores `original_image` via `LocalFileArtifactStore` → creates `InspectionORM(PROCESSING)` in Transaction 1 → executes bounded `worker_manager.submit_and_wait(dispatcher.dispatch, ..., timeout_sec=INFERENCE_TIMEOUT_SEC)` in an isolated thread pool → runs OpenCV postprocessing (for U-Net) → builds Phase 5C `InspectionEvidence` → evaluates `QCDecisionEngine` → renders & stores visual PNG artifacts → commits `ModelExecutionORM`, `QCDecisionORM`, and `ArtifactMetadataORM` in Transaction 2.

### 3.2 `GET /inspections/{inspection_id}` (`200 OK` → `InspectionResponse`)
- Eagerly loads `model_executions`, `qc_decisions`, and `artifacts` via `InspectionRepository.get_by_id(..., include_relations=True)` (zero N+1 queries).
- Preserves distinct PatchCore raw k-NN distances and U-Net sigmoid probability/component metrics without exposing local filesystem paths or DB secrets. Returns `404 ERR_INSPECTION_NOT_FOUND` for unknown UUIDs.

### 3.3 `GET /inspections/{inspection_id}/overlay` (`200 OK` → PNG/JPEG bytes)
- Optional query `artifact_type`: `original_image | patchcore_heatmap | unet_probability_map | unet_binary_mask | unet_bbox_overlay | composite_visualization`.
- When omitted, selects the first persisted artifact along `DEFAULT_OVERLAY_PRIORITY`: `composite_visualization → unet_bbox_overlay → patchcore_heatmap → unet_probability_map → unet_binary_mask → original_image`.
- Verifies inspection ownership and SHA-256 integrity on read, returning headers `X-Artifact-SHA256`, `X-Artifact-Type`, and `Cache-Control: no-store`.

### 3.4 `GET /analytics/overview` (`200 OK` → `AnalyticsOverviewResponse`)
- Optional filters: `category`, `start_date`, `end_date` (UTC-normalized; `start_date > end_date` returns `422 ERR_INVALID_DATE_RANGE`).
- Uses SQL `COUNT`/`GROUP BY` aggregations (`total_inspections`, `completed_inspections`, `partial_failure_inspections`, `failed_inspections`, `counts_by_category`, `counts_by_lifecycle_status`, `counts_by_qc_disposition`, `counts_by_model_mode`), separating lifecycle states from QC dispositions and rejecting DB unavailability with `503`.

### 3.5 `GET /models` (`200 OK` → `ModelsCatalogResponse`)
- Evaluates `ModelRegistry.verify_category(cat)` per category without fabricating availability or exposing local filesystem paths. Returns `available`, `verified`, `backbone`, `score_space`, `protocol`, `calibrated_threshold`, `artifact_sha256`, and safe `verification_error`.

---

## 4. Database Transactions, Artifact Consistency & Concurrency Limits

- **Database Transactions & Two-Phase Cleanup:** Database commits/rollbacks and local filesystem writes are independent operations (no distributed 2PC). Original image write + Transaction 1 establish the auditable inspection record; if Transaction 1 fails, the original file is removed cleanly. During Phase 2, visual artifacts (`patchcore_heatmap`, `unet_probability_map`, `unet_binary_mask`, `unet_bbox_overlay`, `composite_visualization`) are tracked in `visual_keys`; if postprocessing, QC evaluation, or Transaction 2 fails, SQLAlchemy rolls back Phase 2 rows, `cleanup_created(visual_keys)` removes *only* newly written visual files (never pre-existing files), and the inspection row is marked `FAILED`. Residual orphan risk exists only on sudden process termination (`SIGKILL`) between disk write and cleanup.
- **No Early Permit Release on Timeout or Disconnect:** All inference execution routes through `InferenceWorkerManager` (`src/api/worker_manager.py`). An `asyncio.Semaphore` permit is held for the entire lifetime of the underlying worker thread, never released by `async with` on `asyncio.wait_for` timeout or request cancellation.

---

## 5. Inference Worker Lifecycle, Timeout Semantics & Concurrency Guarantees

1. **Why Synchronous PyTorch CPU Forward Passes Cannot Be Forcibly Killed:** PyTorch, NumPy, and OpenCV execute compute-heavy inference inside native C/C++/OpenMP extensions without safe asynchronous preemption hooks. Python's `asyncio.wait_for` only cancels the awaiting coroutine; it cannot terminate an OS worker thread running native code without risking memory corruption or leaked locks.
2. **Isolated `ThreadPoolExecutor` & Decoupled `asyncio.Future` Waiter:** `InferenceWorkerManager` owns a dedicated `concurrent.futures.ThreadPoolExecutor(max_workers=MAX_CONCURRENT_INFERENCES)` instead of FastAPI's shared default thread pool. Request handlers acquire an `asyncio.Semaphore(MAX_CONCURRENT_INFERENCES)` permit and then await a decoupled `asyncio.Future` (`waiter`) via `asyncio.wait_for(..., timeout=remaining)`. The `concurrent.futures.Future` (`cf_future`) is never directly cancelled by request timeout or client disconnect.
3. **Permit Ownership & Single-Release Guarantee:** Only `cf_future`'s completion callback (`_on_worker_done`), firing after the synchronous worker function actually exits (success or exception), removes the worker from `_active_workers`, retrieves any exception (preventing unretrieved-exception warnings), and schedules `sem.release()` onto the ASGI event loop once (guarded by an idempotent `done_handled` flag under `threading.Lock`).
4. **Timeout Semantics (`504 ERR_INFERENCE_TIMEOUT`):** If waiting for a permit or waiting for the active worker exceeds `INFERENCE_TIMEOUT_SEC`, the HTTP request raises `InferenceTimeoutAPIError` (`504`), and `InspectionApplicationService` transitions the inspection row from `PENDING`/`PROCESSING` to `FAILED`. If a worker was already running, it retains its concurrency permit until the native thread exits, at which point the permit recovers for future requests and the late `DispatchResult` is discarded (never triggering postprocessing, QC evaluation, visual artifact writes, or DB completion updates). Requests still queued for a permit timeout cleanly without entering the executor.
5. **Cancellation / Client Disconnect Semantics:** On `asyncio.CancelledError`, `InspectionApplicationService` uses `asyncio.shield(...)` to mark the inspection row `FAILED` (without clobbering already-terminal states) and re-raises `CancelledError`. An already-running worker continues holding its permit until thread exit so concurrency invariants remain intact.
6. **Sequential `dual` Execution in One Worker Slot:** When `model_mode="dual"`, `InferenceDispatcher.dispatch(...)` executes PatchCore followed sequentially by U-Net inside a **single** worker-pool submission (`1` dual inspection = `1` permit and `1` worker slot, never nested pool submissions).
7. **Graceful Lifespan Shutdown (`SHUTDOWN_GRACE_PERIOD_SEC`):** On application shutdown, `build_lifespan` marks `container.is_ready = False` and awaits `container.worker_manager.shutdown(grace_period_sec=cfg.SHUTDOWN_GRACE_PERIOD_SEC)`. New submissions immediately receive `503 ERR_SERVICE_SHUTTING_DOWN`. The manager waits up to the configured grace period without falsely cancelling active threads; `dispatcher.clear_cache()` executes only when all active workers drain (`drained=True`), followed by `DatabaseManager.dispose()`.
8. **Event-Loop Affinity:** Asynchronous semaphore and waiter delivery bind cleanly to the active ASGI event loop, while executor threads communicate completion back solely through `loop.call_soon_threadsafe(...)`.
9. **Residual Native Thread Limitation:** If a pathological native PyTorch/OpenCV call hangs past `SHUTDOWN_GRACE_PERIOD_SEC`, `shutdown` logs a warning, skips `dispatcher.clear_cache()`, and shuts down the executor non-blocking (`wait=False`); the OS thread still persists until process termination, and capacity stays strictly capped while timed-out workers finish.

---

## 6. HTTP Error Mapping Summary

| Condition | HTTP | `error_code` |
| :--- | :--- | :--- |
| Missing/empty upload | `400` | `ERR_MISSING_UPLOAD` / `ERR_EMPTY_UPLOAD` |
| Oversized upload (`> MAX_UPLOAD_SIZE_MB`) | `413` | `ERR_PAYLOAD_TOO_LARGE` |
| Unsupported MIME or image format | `415` | `ERR_INVALID_IMAGE_FORMAT` |
| Corrupt image / bad dimensions / bad category / mode / query | `422` | `ERR_CORRUPT_IMAGE` / `ERR_INVALID_DIMENSIONS` / `ERR_UNSUPPORTED_CATEGORY` / `ERR_UNSUPPORTED_MODEL_MODE` |
| Unknown inspection or artifact | `404` | `ERR_INSPECTION_NOT_FOUND` / `ERR_ARTIFACT_NOT_FOUND` |
| Registry/artifact/DB unavailable / shutting down | `503` | `ERR_MODEL_UNAVAILABLE` / `ERR_DATABASE_UNAVAILABLE` / `ERR_SERVICE_SHUTTING_DOWN` |
| Inference timeout | `504` | `ERR_INFERENCE_TIMEOUT` |
| Inference / QC / DB / Storage / Internal failure | `500` | `ERR_INFERENCE_FAILED` / `ERR_POSTPROCESSING_FAILED` / `ERR_QC_EVALUATION_FAILED` / `ERR_DATABASE_ERROR` / `ERR_STORAGE_FAILED` / `ERR_INTERNAL_SERVER_ERROR` |

---

## 7. Local Development Startup & Testing

Start server locally (requires configured `DATABASE_URL`):
```powershell
$env:DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/visioninspect"
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

Run Phase 5E / 5E.1 tests:
```powershell
python -m pytest tests/test_api_app_and_models.py tests/test_api_inspections.py tests/test_api_analytics.py tests/test_api_inference_concurrency.py -v
```

**Consumed by Phase 5F (React Frontend):** Upload workbench (`POST /inspections`), detail view & overlay viewer (`GET /inspections/{id}`, `GET /inspections/{id}/overlay`), dashboard yield/counts (`GET /analytics/overview`), and category/model readiness (`GET /models`).
