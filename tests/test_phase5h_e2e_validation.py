"""Phase 5H — Comprehensive E2E Validation Matrix, API Contracts, Failure & Reliability Suite."""

from __future__ import annotations

import hashlib
import io
import json
import uuid
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import create_app
from src.api.dependencies import require_authenticated_user
from src.core.config import Settings
from auth_test_helpers import authenticate_sync_client, fake_authenticated_context
from src.database import ArtifactMetadataORM, Base, InspectionORM
from src.inference.base import ModelExecutionError, PatchCoreRawOutput, RunnerPrediction, UNetRawOutput
from src.inference.dispatcher import DispatchResult, InferenceDispatcher
from src.inference.registry import ModelRegistry
from src.quality import QCDecisionEngine, evidence_from_phase5b, load_qc_policy
from src.storage import ArtifactStore, LocalFileArtifactStore

REPO_ROOT = Path(__file__).resolve().parent.parent
EXPECTED_UNET_THRESHOLDS = {"bottle": 0.60, "metal_nut": 0.55, "tile": 0.75}


class _AsyncSessionSyncBridge:
    def __init__(self, sync_session: Session) -> None:
        self._sync = sync_session

    def __enter__(self) -> "_AsyncSessionSyncBridge":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._sync.close()

    def add(self, instance: Any) -> None:
        self._sync.add(instance)

    async def flush(self) -> None:
        self._sync.flush()

    async def execute(self, stmt: Any, *args: Any, **kwargs: Any) -> Any:
        return self._sync.execute(stmt, *args, **kwargs)

    async def commit(self) -> None:
        self._sync.commit()

    async def rollback(self) -> None:
        self._sync.rollback()

    async def close(self) -> None:
        self._sync.close()


def _make_sqlite_session_factory() -> Any:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn: Any, _conn_record: Any) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    sync_maker = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    return lambda: _AsyncSessionSyncBridge(sync_maker())


def _png_bytes(w: int = 256, h: int = 256) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (150, 120, 95)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeDispatcher:
    def __init__(self, mode_behavior: str = "normal") -> None:
        self.mode_behavior = mode_behavior

    def clear_cache(self) -> None:
        return None

    def dispatch(
        self,
        image: Any,
        category: str,
        *,
        mode: str = "dual",
        allow_partial_failure: bool = True,
    ) -> DispatchResult:
        if self.mode_behavior == "total_fail":
            raise ModelExecutionError("Injected total inference failure")

        rgb = np.full((256, 256, 3), 130, dtype=np.uint8)
        amap = np.full((256, 256), 4.2, dtype=np.float32)
        prob = np.zeros((256, 256), dtype=np.float32)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[16:40, 16:40] = 1
        prob[16:40, 16:40] = 0.91

        pc_pred = (
            RunnerPrediction(
                category=category,
                model_type="patchcore",
                artifact_sha256="a" * 64,
                protocol="protocol_b",
                inference_duration_ms=4.0,
                input_width=256,
                input_height=256,
                processed_width=256,
                processed_height=256,
                device="cpu",
                success=True,
                patchcore_output=PatchCoreRawOutput(
                    category=category,
                    protocol="protocol_b",
                    score_space="unbounded_euclidean_knn_distance",
                    anomaly_score=4.5,
                    calibrated_threshold=3.8991,
                    is_anomaly=True,
                    confidence_margin=0.6009,
                    anomaly_map=amap,
                    calibration_protocol="protocol_b_supervised_unet",
                    artifact_sha256="a" * 64,
                ),
            )
            if (mode in ("patchcore", "dual") and self.mode_behavior != "partial_pc_fail")
            else None
        )

        un_pred = (
            RunnerPrediction(
                category=category,
                model_type="unet",
                artifact_sha256="b" * 64,
                protocol=None,
                inference_duration_ms=6.0,
                input_width=256,
                input_height=256,
                processed_width=256,
                processed_height=256,
                device="cpu",
                success=True,
                unet_output=UNetRawOutput(
                    category=category,
                    score_space="sigmoid_pixel_probability",
                    probability_map=prob,
                    binary_mask=mask,
                    calibrated_threshold=EXPECTED_UNET_THRESHOLDS.get(category, 0.60),
                    threshold_source="calibrated",
                    predicted_defect_pixels=576,
                    predicted_defect_area_pct=(576 / 65536) * 100.0,
                    max_probability=0.91,
                    mean_probability=0.02,
                    checkpoint_sha256="b" * 64,
                ),
            )
            if mode in ("unet", "dual")
            else None
        )

        errors: Dict[str, str] = {}
        if mode == "dual" and self.mode_behavior == "partial_pc_fail":
            errors["patchcore"] = "Injected PatchCore fault"

        return DispatchResult(
            category=category,
            mode=mode,
            protocol="protocol_b",
            status="PARTIAL_FAILURE" if errors else "COMPLETED",
            success=not errors,
            partial_failure=bool(errors),
            device="cpu",
            input_width=256,
            input_height=256,
            processed_width=256,
            processed_height=256,
            total_duration_ms=10.0,
            patchcore_duration_ms=4.0 if pc_pred else None,
            unet_duration_ms=6.0 if un_pred else None,
            patchcore_prediction=pc_pred,
            unet_prediction=un_pred,
            errors=errors,
            original_rgb=rgb,
        )


def test_phase2_category_model_mode_matrix_all_9_combinations() -> None:
    """Validates all 9 Category x Model Mode combinations on approved validation images."""
    val_manifest_path = (
        REPO_ROOT / "data" / "splits" / "protocol_b_supervised_unet" / "val_manifest.json"
    )
    dataset_root = REPO_ROOT / "data" / "raw" / "mvtec_ad"
    if not val_manifest_path.is_file() or not dataset_root.is_dir():
        pytest.skip("Validation dataset not present on disk.")

    val_data = json.loads(val_manifest_path.read_text(encoding="utf-8"))
    settings = Settings()
    registry = ModelRegistry.from_settings(settings, project_root=REPO_ROOT)
    dispatcher = InferenceDispatcher(registry=registry, device="cpu")
    qc_engine = QCDecisionEngine()

    seen_pc_hashes: Dict[str, str] = {}
    seen_unet_hashes: Dict[str, str] = {}

    try:
        for category in ("bottle", "metal_nut", "tile"):
            ver = registry.verify_category(category)
            rec = next(r for r in val_data["records"] if r["category"] == category)
            img_path = dataset_root / rec["image_path"]
            assert img_path.is_file()
            raw_bytes = img_path.read_bytes()

            for mode in ("patchcore", "unet", "dual"):
                res = dispatcher.dispatch(raw_bytes, category, mode=mode, allow_partial_failure=False)
                assert res.category == category
                assert res.mode == mode
                assert res.protocol == "protocol_b"
                assert res.success is True
                assert res.partial_failure is False
                assert (res.processed_width, res.processed_height) == (256, 256)

                if mode in ("patchcore", "dual"):
                    assert res.patchcore_prediction is not None
                    pc = res.patchcore_prediction.patchcore_output
                    assert pc is not None
                    assert pc.category == category
                    assert pc.score_space == "unbounded_euclidean_knn_distance"
                    assert np.isfinite(pc.anomaly_score)
                    assert pc.calibrated_threshold == pytest.approx(ver.patchcore_threshold)
                    assert pc.anomaly_map.shape == (256, 256)
                    assert np.all(np.isfinite(pc.anomaly_map))
                    assert pc.artifact_sha256 == ver.patchcore_sha256
                    seen_pc_hashes[category] = pc.artifact_sha256

                if mode in ("unet", "dual"):
                    assert res.unet_prediction is not None
                    un = res.unet_prediction.unet_output
                    assert un is not None
                    assert un.category == category
                    assert un.score_space == "sigmoid_pixel_probability"
                    assert un.calibrated_threshold == pytest.approx(EXPECTED_UNET_THRESHOLDS[category])
                    assert un.calibrated_threshold == pytest.approx(ver.unet_threshold)
                    assert un.probability_map.shape == (256, 256)
                    assert un.binary_mask.shape == (256, 256)
                    assert np.all(np.isfinite(un.probability_map))
                    assert float(np.min(un.probability_map)) >= 0.0
                    assert float(np.max(un.probability_map)) <= 1.0
                    assert set(np.unique(un.binary_mask).tolist()).issubset({0, 1})
                    assert un.checkpoint_sha256 == ver.unet_sha256
                    seen_unet_hashes[category] = un.checkpoint_sha256

                if mode == "patchcore":
                    assert res.unet_prediction is None
                elif mode == "unet":
                    assert res.patchcore_prediction is None
                else:
                    # Dual mode runs both independently and preserves UNDECIDED under unconfigured policy
                    evidence = evidence_from_phase5b(res, None)
                    policy = load_qc_policy(category, policy_dir=REPO_ROOT / "configs" / "quality")
                    decision = qc_engine.evaluate(evidence, policy)
                    assert decision.disposition.value == "UNDECIDED"
                    assert decision.policy_configured is False

        # Confirm strictly distinct category checkpoints (no cross-category leakage)
        assert len(set(seen_pc_hashes.values())) == 3
        assert len(set(seen_unet_hashes.values())) == 3
    finally:
        dispatcher.clear_cache()


def test_phase3_and_4_api_contracts_errors_and_artifact_integrity(tmp_path: Path) -> None:
    store_root = tmp_path / "store"
    session_factory = _make_sqlite_session_factory()
    settings = Settings(
        ARTIFACT_STORE_ROOT=store_root,
        MAX_UPLOAD_SIZE_MB=1,
        MAX_CONCURRENT_INFERENCES=1,
    )
    app = create_app(
        settings,
        session_factory_override=session_factory,
        dispatcher_override=_FakeDispatcher("normal"),  # type: ignore[arg-type]
        artifact_store_override=LocalFileArtifactStore(store_root),
        verify_registry_on_startup=True,
        require_database=True,
    )

    with TestClient(app) as client:
        # Health & readiness & models (public probes/catalog)
        assert client.get("/health").status_code == 200
        r_ready = client.get("/ready")
        assert r_ready.status_code == 200
        assert r_ready.json()["status"] == "ready"
        assert client.get("/models").status_code == 200
        authenticate_sync_client(client)

        # Valid upload + X-Request-ID round-trip
        req_id = "phase5h-e2e-req-0001"
        r_ok = client.post(
            "/inspections",
            headers={"X-Request-ID": req_id},
            files={"image": ("valid.png", _png_bytes(), "image/png")},
            data={"category": "bottle", "model_mode": "dual"},
        )
        assert r_ok.status_code == 201
        assert r_ok.headers["X-Request-ID"] == req_id
        body = r_ok.json()
        insp_id = body["inspection_id"]
        assert body["lifecycle_status"] == "COMPLETED"
        assert len(body["artifacts"]) == 6

        # Overlay retrieval & SHA-256 verification
        r_ov = client.get(f"/inspections/{insp_id}/overlay?artifact_type=composite_visualization")
        assert r_ov.status_code == 200
        assert r_ov.headers["Content-Type"] == "image/png"
        assert r_ov.headers["X-Artifact-SHA256"] == hashlib.sha256(r_ov.content).hexdigest()

        # Analytics valid + invalid date range
        assert client.get("/analytics/overview").json()["total_inspections"] == 1
        r_bad_dates = client.get(
            "/analytics/overview?start_date=2026-12-10T00:00:00Z&end_date=2026-12-01T00:00:00Z"
        )
        assert r_bad_dates.status_code == 422
        assert r_bad_dates.json()["error_code"] == "ERR_INVALID_DATE_RANGE"

        # Invalid MIME/image format
        r_bad_mime = client.post(
            "/inspections",
            files={"image": ("note.txt", b"hello world", "text/plain")},
            data={"category": "bottle", "model_mode": "dual"},
        )
        assert r_bad_mime.status_code in (415, 422)
        assert set(r_bad_mime.json().keys()) == {"error_code", "message", "request_id", "details"}

        # Oversized upload (> 1 MB)
        big_payload = b"\x89PNG\r\n\x1a\n" + (b"0" * (1024 * 1024 + 64))
        r_big = client.post(
            "/inspections",
            files={"image": ("huge.png", big_payload, "image/png")},
            data={"category": "bottle", "model_mode": "dual"},
        )
        assert r_big.status_code == 413
        assert r_big.json()["error_code"] == "ERR_PAYLOAD_TOO_LARGE"

        # Unsupported category & invalid mode
        r_cat = client.post(
            "/inspections",
            files={"image": ("valid.png", _png_bytes(), "image/png")},
            data={"category": "carpet", "model_mode": "dual"},
        )
        assert r_cat.status_code == 422
        assert r_cat.json()["error_code"] == "ERR_UNSUPPORTED_CATEGORY"

        r_mode = client.post(
            "/inspections",
            files={"image": ("valid.png", _png_bytes(), "image/png")},
            data={"category": "bottle", "model_mode": "ensemble"},
        )
        assert r_mode.status_code == 422
        assert r_mode.json()["error_code"] == "ERR_UNSUPPORTED_MODEL_MODE"

        # Unknown inspection ID & invalid artifact query
        assert client.get(f"/inspections/{uuid.uuid4()}").status_code == 404
        assert client.get(f"/inspections/{insp_id}/overlay?artifact_type=unknown").status_code == 422

        # Corrupt artifact file on disk -> fails SHA-256 verification cleanly without returning bad bytes
        with session_factory() as s:
            art_row = s._sync.execute(
                select(ArtifactMetadataORM).where(
                    ArtifactMetadataORM.inspection_id == uuid.UUID(insp_id),
                    ArtifactMetadataORM.artifact_type == "composite_visualization",
                )
            ).scalar_one()
            target_file = store_root / art_row.storage_key
            assert target_file.is_file()
            target_file.write_bytes(b"corrupted-png-bytes")

        r_corrupt = client.get(f"/inspections/{insp_id}/overlay?artifact_type=composite_visualization")
        assert r_corrupt.status_code == 500
        assert r_corrupt.json()["error_code"] == "ERR_STORAGE_FAILED"
        assert str(store_root) not in r_corrupt.text

        # Delete artifact file -> safe missing-artifact 404 without path leakage
        target_file.unlink()
        r_missing = client.get(f"/inspections/{insp_id}/overlay?artifact_type=composite_visualization")
        assert r_missing.status_code == 404
        assert r_missing.json()["error_code"] == "ERR_ARTIFACT_NOT_FOUND"
        assert str(store_root) not in r_missing.text


def test_phase5_failure_injection_db_storage_and_cleanup(tmp_path: Path) -> None:
    # 1. Partial dual-mode failure persists PARTIAL_FAILURE + UNDECIDED
    store1 = tmp_path / "s1"
    app_partial = create_app(
        Settings(ARTIFACT_STORE_ROOT=store1),
        session_factory_override=_make_sqlite_session_factory(),
        dispatcher_override=_FakeDispatcher("partial_pc_fail"),  # type: ignore[arg-type]
        artifact_store_override=LocalFileArtifactStore(store1),
        verify_registry_on_startup=False,
    )
    with TestClient(app_partial) as client:
        authenticate_sync_client(client)
        r_part = client.post(
            "/inspections",
            files={"image": ("p.png", _png_bytes(), "image/png")},
            data={"category": "bottle", "model_mode": "dual"},
        )
        assert r_part.status_code == 201
        pj = r_part.json()
        assert pj["lifecycle_status"] == "PARTIAL_FAILURE"
        assert pj["qc_decision"]["disposition"] == "UNDECIDED"
        statuses = {m["model_type"]: m["execution_status"] for m in pj["model_executions"]}
        assert statuses == {"patchcore": "FAILED", "unet": "SUCCEEDED"}

    # 2. Total model failure marks inspection FAILED cleanly
    store2 = tmp_path / "s2"
    sf2 = _make_sqlite_session_factory()
    app_fail = create_app(
        Settings(ARTIFACT_STORE_ROOT=store2),
        session_factory_override=sf2,
        dispatcher_override=_FakeDispatcher("total_fail"),  # type: ignore[arg-type]
        artifact_store_override=LocalFileArtifactStore(store2),
        verify_registry_on_startup=False,
    )
    with TestClient(app_fail, raise_server_exceptions=False) as client:
        authenticate_sync_client(client)
        r_fail = client.post(
            "/inspections",
            files={"image": ("f.png", _png_bytes(), "image/png")},
            data={"category": "bottle", "model_mode": "dual"},
        )
        assert r_fail.status_code == 500
    with sf2() as s2:
        row = s2._sync.execute(select(InspectionORM)).scalar_one()
        assert row.lifecycle_status == "FAILED"

    # 3. Artifact storage failure leaves zero orphaned DB rows
    store3 = tmp_path / "s3"
    sf3 = _make_sqlite_session_factory()

    class _FailingStore(LocalFileArtifactStore):
        def store_bytes(self, **kwargs: Any) -> Any:
            raise OSError("Simulated disk full")

    app_store_err = create_app(
        Settings(ARTIFACT_STORE_ROOT=store3),
        session_factory_override=sf3,
        dispatcher_override=_FakeDispatcher("normal"),  # type: ignore[arg-type]
        artifact_store_override=_FailingStore(store3),
        verify_registry_on_startup=False,
    )
    with TestClient(app_store_err, raise_server_exceptions=False) as client:
        authenticate_sync_client(client)
        r_se = client.post(
            "/inspections",
            files={"image": ("d.png", _png_bytes(), "image/png")},
            data={"category": "bottle", "model_mode": "dual"},
        )
        assert r_se.status_code == 500
    with sf3() as s3:
        assert s3._sync.execute(select(InspectionORM)).scalars().all() == []

    # 4. Unconfigured DB -> /analytics/overview 503 while /health remains 200
    app_no_db = create_app(
        Settings(ARTIFACT_STORE_ROOT=tmp_path / "s4"),
        artifact_store_override=LocalFileArtifactStore(tmp_path / "s4"),
        verify_registry_on_startup=False,
    )
    app_no_db.dependency_overrides[require_authenticated_user] = fake_authenticated_context
    with TestClient(app_no_db) as client:
        assert client.get("/health").status_code == 200
        r_nodb = client.get("/analytics/overview")
        assert r_nodb.status_code == 503
        assert r_nodb.json()["error_code"] == "ERR_DATABASE_UNAVAILABLE"

    # 5. Phase 2 commit failure after visual writes cleans up visual artifacts cleanly
    store5 = tmp_path / "s5"
    sf5 = _make_sqlite_session_factory()
    app_p2_fail = create_app(
        Settings(ARTIFACT_STORE_ROOT=store5),
        session_factory_override=sf5,
        dispatcher_override=_FakeDispatcher("normal"),  # type: ignore[arg-type]
        artifact_store_override=LocalFileArtifactStore(store5),
        verify_registry_on_startup=False,
    )
    with TestClient(app_p2_fail, raise_server_exceptions=False) as client:
        authenticate_sync_client(client)
        # Inject failure on QC engine evaluate AFTER inference succeeds & visuals would render
        def _boom_qc(*_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("Injected Phase 2 QC persistence failure")

        app_p2_fail.state.container.qc_engine.evaluate = _boom_qc  # type: ignore[method-assign]
        r_p2 = client.post(
            "/inspections",
            files={"image": ("p2.png", _png_bytes(), "image/png")},
            data={"category": "bottle", "model_mode": "dual"},
        )
        assert r_p2.status_code == 500
    with sf5() as s5:
        insp_row = s5._sync.execute(select(InspectionORM)).scalar_one()
        assert insp_row.lifecycle_status == "FAILED"
        art_rows = s5._sync.execute(select(ArtifactMetadataORM)).scalars().all()
        assert len(art_rows) == 1  # Only original_image; zero visual rows committed
