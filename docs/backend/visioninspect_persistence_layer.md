# VisionInspect AI — Phase 5D Database & Artifact Persistence Architecture

> **Environment Status Disclosure:**
> - Zero production database credentials are included or defaulted anywhere in code, YAML, or `alembic.ini`.
> - PostgreSQL migrations (`alembic upgrade head`) were **not** executed against a live PostgreSQL instance because `alembic`, `asyncpg`, and a configured PostgreSQL server are not present in this local environment.
> - **No** raw image binaries or PyTorch tensors are stored inside PostgreSQL; only sanitized metadata, cryptographic SHA-256 digests, and relative UUID storage keys are persisted in SQL.
> - Repository QC policies remain explicitly `UNCONFIGURED` (`policy_configured: false`) until organizational tolerances are supplied and approved.
> - Phase 5D exposes zero HTTP endpoints (FastAPI integration belongs to Phase 5E).

---

## 1. Persistence Architecture Overview

Phase 5D splits durable inspection storage cleanly across two decoupled layers:
1. **Relational Persistence (`src/database/`):** Async SQLAlchemy 2.0 ORM (`AsyncEngine`, `async_sessionmaker`, focused repositories, and `AsyncUnitOfWork`) targeting PostgreSQL (`postgresql+asyncpg://`) managed via Alembic (`alembic/`).
2. **External Binary Storage (`src/storage/`):** Abstract `ArtifactStore` interface and atomic `LocalFileArtifactStore` anchored at `Settings.ARTIFACT_STORE_ROOT` (`artifacts/inspections`).

```
+-------------------------------------------------------------------+
|  Caller (Phase 5E FastAPI / Service Coordinator)                  |
+-------------------------------+-----------------------------------+
        |                                       |
        | 1. Write PNG / image bytes            | 2. Begin AsyncUnitOfWork
        v                                       v
+-----------------------+       +-----------------------------------+
| LocalFileArtifactStore|       | AsyncUnitOfWork (1 AsyncSession)   |
|  - UUID storage keys  |       |  - InspectionRepository           |
|  - Atomic tmp+replace |       |  - ModelExecutionRepository       |
|  - SHA-256 check      |       |  - QCDecisionRepository           |
+-----------------------+       |  - ArtifactMetadataRepository     |
                                +-----------------------------------+
```

---

## 2. ORM Entities & Relationships (`src/database/models/`)

1. **`InspectionORM` (`inspections`):** Master record holding UUID PK, `category`, `execution_mode` (`patchcore | unet | dual`), `lifecycle_status` (`PENDING | PROCESSING | COMPLETED | PARTIAL_FAILURE | FAILED`), UTC timestamps, sanitized image display metadata (`original_filename`, `original_content_type`, `original_size_bytes`, `original_image_sha256`), original/processed dimensions, and `total_duration_ms`. Indexed on `(category, lifecycle_status, created_at)` for paginated history queries.
2. **`ModelExecutionORM` (`model_executions`):** Separate per-model execution rows (`UNIQUE(inspection_id, model_type)`, `ON DELETE CASCADE`) keeping PatchCore `unbounded_euclidean_knn_distance` (`raw_anomaly_score`, `calibrated_threshold`, `is_anomaly`, `model_protocol`) strictly separate from U-Net `sigmoid_pixel_probability` (`has_defect_pixels`, `component_count`, `predicted_defect_pixels`, `predicted_defect_area_pct`, `max_probability`, `components_summary`).
3. **`QCDecisionORM` (`qc_decisions`):** Persists Phase 5C `QCDecisionResult` via `QCDecisionORM.from_qc_result(...)`, retaining `disposition` (`PASS | REVIEW | REWORK | REJECT | UNDECIDED`), `operational_status`, `model_agreement`, `policy_version`, `policy_configured`, `approval_status`, `reason_codes`, `explanation`, `warnings`, `evidence_summary`, and `model_identities`. Indexed on `(inspection_id, decided_at)` to preserve historical audit trails.
4. **`ArtifactMetadataORM` (`artifact_metadata`):** Persists relative UUID `storage_key` (unique), `artifact_type` (`original_image | patchcore_heatmap | unet_probability_map | unet_binary_mask | unet_bbox_overlay | composite_visualization`), `content_type`, `size_bytes`, `sha256`, and `created_at` (`UNIQUE(inspection_id, artifact_type)`).

All relationships specify `lazy="raise"` by default to prevent accidental N+1 queries; repositories use explicit `selectinload(...)` when `include_relations=True`.

---

## 3. Database Configuration & Lifecycle (`src/core/config.py`, `src/database/session.py`)

- `DATABASE_URL` remains `Optional[SecretStr] = None`, validating strictly `postgresql+asyncpg://...` URLs when provided and redacting credentials in `repr`/`str`/`safe_model_dump()`.
- Pool settings: `DB_POOL_SIZE` (default `5`), `DB_MAX_OVERFLOW` (default `10`), `DB_POOL_TIMEOUT_SEC` (default `30.0`), `DB_POOL_RECYCLE_SEC` (default `1800`), `DB_ECHO` (`False`).
- `DatabaseManager(settings)` performs **no** engine creation or connection on import; `initialize()` raises `DatabaseNotConfiguredError` if `DATABASE_URL is None` or `DatabaseDriverUnavailableError` if `asyncpg` is not installed. Always close pools cleanly with `await db_manager.dispose()`.

---

## 4. Alembic Migration Workflow (`alembic.ini`, `alembic/env.py`)

- [alembic.ini](file:///d:/Personal%20Projects/AI%20Projects/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform/alembic.ini) intentionally contains no URL or password.
- [env.py](file:///d:/Personal%20Projects/AI%20Projects/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform/alembic/env.py) reads `Settings.DATABASE_URL` at runtime, binds `Base.metadata`, and runs async migrations (`async_engine_from_config`).
- Initial revision: [001_initial_schema.py](file:///d:/Personal%20Projects/AI%20Projects/Manufacturing-Defect-Detection-and-Automated-Quality-Inspection-Platform/alembic/versions/001_initial_schema.py).
- When PostgreSQL + `alembic` + `asyncpg` are available:
  ```powershell
  $env:DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/visioninspect"
  alembic upgrade head
  ```

---

## 5. Repository & Unit-of-Work Usage

```python
from src.database import AsyncUnitOfWork, DatabaseManager, InspectionORM, QCDecisionORM
from src.storage import ArtifactType, LocalFileArtifactStore

store = LocalFileArtifactStore.from_settings(settings)
created_keys: list[str] = []

try:
    stored = store.store_bytes(
        inspection_id=inspection_id,
        artifact_type=ArtifactType.ORIGINAL_IMAGE,
        data=raw_png_bytes,
        content_type="image/png",
    )
    created_keys.append(stored.storage_key)

    async with AsyncUnitOfWork(db_manager.session_factory) as uow:
        await uow.inspections.create(
            InspectionORM(id=inspection_id, category="bottle", execution_mode="dual", lifecycle_status="COMPLETED")
        )
        await uow.qc_decisions.create(
            QCDecisionORM.from_qc_result(inspection_id=inspection_id, result=qc_decision)
        )
except Exception:
    # PostgreSQL rollback does NOT delete written files; clean up newly written keys only:
    store.cleanup_created(created_keys)
    raise
```

---

## 6. Filesystem Safety & Consistency Boundaries

1. **No Path Trust:** `LocalFileArtifactStore` ignores raw user filenames and generates `<inspection_id>/<artifact_type>/<uuid4>.<ext>` keys, rejecting `..`, backslashes, drive letters, leading slashes, and symlink escapes.
2. **Atomic Write + Integrity:** Writes into a temporary `.tmp-<uuid>` file, calls `flush()` + `os.fsync()`, verifies byte length & SHA-256 before `os.replace(...)`, re-verifies SHA-256 after replace, and forbids overwriting existing files by default (`overwrite=False`).
3. **Database / Filesystem Non-Atomicity:** PostgreSQL commits/rollbacks and local filesystem writes are independent operations (no distributed 2PC). Store files cleanly before/around the Unit of Work, clean up ONLY keys newly created in that operation (`cleanup_created`), and treat orphaned cleanup retries idempotently.

---

## 7. Testing Commands & Integration Roadmap

Run Phase 5D tests:
```powershell
python -m pytest tests/test_database_config_and_orm.py tests/test_repositories_and_uow.py tests/test_artifact_storage.py -v
```

**Deferred to Phase 5E:** FastAPI multipart ingestion endpoints, request dependency injection of `AsyncUnitOfWork` and `LocalFileArtifactStore`, RFC 7807 persistence error envelopes, and overlay streaming routes.
