"""Focused tests for POST /inspections, GET /inspections/{id}, and GET /inspections/{id}/overlay."""

from __future__ import annotations

import io
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import create_app
from src.core.config import Settings
from auth_test_helpers import authenticate_sync_client
from src.database import Base
from src.inference.base import (
    ModelExecutionError,
    PatchCoreRawOutput,
    RunnerPrediction,
    UNetRawOutput,
)
from src.inference.dispatcher import DispatchResult
from src.storage import LocalFileArtifactStore

REPO_ROOT = Path(__file__).resolve().parent.parent


class _AsyncSessionSyncBridge:
    def __init__(self, sync_session: Session) -> None:
        self._sync = sync_session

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
    def _enable_fk(dbapi_conn, _conn_record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    sync_maker = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    return lambda: _AsyncSessionSyncBridge(sync_maker())


def _png_bytes(w: int = 256, h: int = 256) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (180, 90, 60)).save(buf, format="PNG")
    return buf.getvalue()


class _FakeDispatcher:
    def __init__(self, *, scenario: str = "normal_dual", delay_sec: float = 0.0) -> None:
        self.scenario = scenario
        self.delay_sec = delay_sec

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
        if self.delay_sec > 0.0:
            time.sleep(self.delay_sec)
        if self.scenario == "both_fail":
            raise ModelExecutionError("Synthetic total failure")

        rgb = np.full((256, 256, 3), 120, dtype=np.uint8)
        amap = np.full((256, 256), 3.1, dtype=np.float32)
        prob = np.zeros((256, 256), dtype=np.float32)
        mask = np.zeros((256, 256), dtype=np.uint8)
        mask[30:50, 30:50] = 1
        prob[30:50, 30:50] = 0.90

        pc_pred = (
            RunnerPrediction(
                category=category,
                model_type="patchcore",
                artifact_sha256="a" * 64,
                protocol="protocol_b",
                inference_duration_ms=5.0,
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
            if (mode in ("patchcore", "dual") and self.scenario != "partial_pc_fail")
            else None
        )

        un_pred = (
            RunnerPrediction(
                category=category,
                model_type="unet",
                artifact_sha256="b" * 64,
                protocol=None,
                inference_duration_ms=7.0,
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
                    calibrated_threshold=0.60,
                    threshold_source="calibrated",
                    predicted_defect_pixels=400,
                    predicted_defect_area_pct=(400 / 65536) * 100.0,
                    max_probability=0.90,
                    mean_probability=0.01,
                    checkpoint_sha256="b" * 64,
                ),
            )
            if mode in ("unet", "dual")
            else None
        )

        errors = {}
        if mode == "dual" and self.scenario == "partial_pc_fail":
            errors["patchcore"] = "PatchCore execution failed"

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
            total_duration_ms=12.0,
            patchcore_duration_ms=5.0 if pc_pred else None,
            unet_duration_ms=7.0 if un_pred else None,
            patchcore_prediction=pc_pred,
            unet_prediction=un_pred,
            errors=errors,
            original_rgb=rgb,
        )


def _make_client(
    tmp_path: Path,
    *,
    dispatcher: Any = None,
    timeout_sec: float = 5.0,
    max_mb: int = 1,
    with_db: bool = True,
) -> TestClient:
    store_root = tmp_path / "api_store"
    settings = Settings(
        ARTIFACT_STORE_ROOT=store_root,
        INFERENCE_TIMEOUT_SEC=timeout_sec,
        MAX_UPLOAD_SIZE_MB=max_mb,
    )
    app = create_app(
        settings,
        session_factory_override=_make_sqlite_session_factory() if with_db else None,
        dispatcher_override=dispatcher or _FakeDispatcher(),  # type: ignore[arg-type]
        artifact_store_override=LocalFileArtifactStore(
            store_root, max_size_bytes=max_mb * 1024 * 1024
        ),
        verify_registry_on_startup=True,
    )
    return TestClient(app, raise_server_exceptions=False)


def test_upload_validation_and_traversal_sanitization(tmp_path: Path) -> None:
    with _make_client(tmp_path, max_mb=1) as client:
        authenticate_sync_client(client)
        # Missing file
        r_miss = client.post("/inspections", data={"category": "bottle", "model_mode": "dual"})
        assert r_miss.status_code == 400 and r_miss.json()["error_code"] == "ERR_MISSING_UPLOAD"

        # Empty file
        r_empty = client.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("empty.png", b"", "image/png")},
        )
        assert r_empty.status_code == 400 and r_empty.json()["error_code"] == "ERR_EMPTY_UPLOAD"

        # Oversized file (> 1 MB)
        r_big = client.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("big.png", b"x" * (1024 * 1024 + 10), "image/png")},
        )
        assert r_big.status_code == 413 and r_big.json()["error_code"] == "ERR_PAYLOAD_TOO_LARGE"

        # Unsupported MIME
        r_mime = client.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("doc.pdf", b"%PDF-1.4", "application/pdf")},
        )
        assert r_mime.status_code == 415 and r_mime.json()["error_code"] == "ERR_INVALID_IMAGE_FORMAT"

        # Corrupt bytes disguised as PNG
        r_bad_bytes = client.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("fake.png", b"not-png-bytes", "image/png")},
        )
        assert r_bad_bytes.status_code == 422 and r_bad_bytes.json()["error_code"] == "ERR_CORRUPT_IMAGE"

        # Too-small image dimensions (8x8 < 16)
        r_dim = client.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("tiny.png", _png_bytes(8, 8), "image/png")},
        )
        assert r_dim.status_code == 422 and r_dim.json()["error_code"] == "ERR_INVALID_DIMENSIONS"

        # Unsupported category & mode
        r_cat = client.post(
            "/inspections",
            data={"category": "gear", "model_mode": "dual"},
            files={"image": ("ok.png", _png_bytes(), "image/png")},
        )
        assert r_cat.status_code == 422 and r_cat.json()["error_code"] == "ERR_UNSUPPORTED_CATEGORY"

        r_mode = client.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "ensemble_blend"},
            files={"image": ("ok.png", _png_bytes(), "image/png")},
        )
        assert r_mode.status_code == 422 and r_mode.json()["error_code"] == "ERR_UNSUPPORTED_MODEL_MODE"

        # Filename traversal sanitized cleanly; succeeds safely inside UUID store
        r_trav = client.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("../../etc/passwd.png", _png_bytes(), "image/png")},
        )
        assert r_trav.status_code == 201
        assert r_trav.json()["original_filename"] == "passwd.png"


def test_dual_single_partial_retrieval_and_overlay_endpoints(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        authenticate_sync_client(client)
        # 1. Dual execution
        r_dual = client.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("part.png", _png_bytes(), "image/png")},
        )
        assert r_dual.status_code == 201
        d = r_dual.json()
        insp_id = d["inspection_id"]
        assert d["lifecycle_status"] == "COMPLETED"
        assert len(d["model_executions"]) == 2
        by_type = {m["model_type"]: m for m in d["model_executions"]}
        assert by_type["patchcore"]["score_space"] == "unbounded_euclidean_knn_distance"
        assert by_type["unet"]["score_space"] == "sigmoid_pixel_probability"
        # Shipped policies are unconfigured -> UNDECIDED preserved
        assert d["qc_decision"]["disposition"] == "UNDECIDED"
        assert "QC_POLICY_UNCONFIGURED" in d["qc_decision"]["reason_codes"]

        # GET /inspections/{id}
        r_get = client.get(f"/inspections/{insp_id}")
        assert r_get.status_code == 200 and r_get.json()["inspection_id"] == insp_id

        # Unknown ID -> 404
        assert client.get(f"/inspections/{uuid.uuid4()}").status_code == 404

        # Overlay retrieval: default composite + explicit artifact type
        r_ov_def = client.get(f"/inspections/{insp_id}/overlay")
        assert r_ov_def.status_code == 200
        assert r_ov_def.headers["X-Artifact-Type"] == "composite_visualization"
        assert r_ov_def.content.startswith(b"\x89PNG")

        r_ov_bbox = client.get(f"/inspections/{insp_id}/overlay?artifact_type=unet_bbox_overlay")
        assert r_ov_bbox.status_code == 200 and r_ov_bbox.headers["X-Artifact-Type"] == "unet_bbox_overlay"

        # Single-model mode: patchcore only -> unet artifact requested returns 404
        r_pc = client.post(
            "/inspections",
            data={"category": "metal_nut", "model_mode": "patchcore"},
            files={"image": ("pc.png", _png_bytes(), "image/png")},
        )
        assert r_pc.status_code == 201
        pc_id = r_pc.json()["inspection_id"]
        assert len(r_pc.json()["model_executions"]) == 1
        assert client.get(f"/inspections/{pc_id}/overlay?artifact_type=unet_binary_mask").status_code == 404

        # Corrupt stored overlay file on disk -> integrity error 500
        for p in (tmp_path / "api_store" / insp_id / "composite_visualization").iterdir():
            p.write_bytes(b"corrupted-png")
        assert client.get(f"/inspections/{insp_id}/overlay").status_code == 500


def test_partial_failure_timeout_and_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Partial dual-model failure -> PARTIAL_FAILURE lifecycle + QC UNDECIDED
    with _make_client(
        tmp_path / "partial",
        dispatcher=_FakeDispatcher(scenario="partial_pc_fail"),
    ) as client_part:
        authenticate_sync_client(client_part)
        r_part = client_part.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("part.png", _png_bytes(), "image/png")},
        )
        assert r_part.status_code == 201
        body = r_part.json()
        assert body["lifecycle_status"] == "PARTIAL_FAILURE"
        assert body["qc_decision"]["disposition"] == "UNDECIDED"

    # 2. Timeout -> 504 ERR_INFERENCE_TIMEOUT + persisted inspection marked FAILED
    with _make_client(
        tmp_path / "timeout",
        dispatcher=_FakeDispatcher(delay_sec=0.35),
        timeout_sec=0.05,
    ) as client_to:
        authenticate_sync_client(client_to)
        r_to = client_to.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("slow.png", _png_bytes(), "image/png")},
        )
        assert r_to.status_code == 504 and r_to.json()["error_code"] == "ERR_INFERENCE_TIMEOUT"
        an = client_to.get("/analytics/overview").json()
        assert an["failed_inspections"] == 1

    # 3. DB error during Phase 2 persistence cleans up ONLY newly written visual files
    preexisting = tmp_path / "cleanup" / "api_store" / "preexisting.png"
    preexisting.parent.mkdir(parents=True, exist_ok=True)
    preexisting.write_bytes(b"keep-preexisting")

    with _make_client(tmp_path / "cleanup") as client_clean:
        authenticate_sync_client(client_clean)
        from src.database.repositories import QCDecisionRepository

        async def _fail_qc_save(*args, **kwargs):
            raise RuntimeError("simulated DB failure")

        monkeypatch.setattr(QCDecisionRepository, "create", _fail_qc_save)
        r_fail = client_clean.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
            files={"image": ("faildb.png", _png_bytes(), "image/png")},
        )
        assert r_fail.status_code == 500
        assert preexisting.is_file()
        # No visual composite files leaked on disk
        composites = list((tmp_path / "cleanup" / "api_store").rglob("*composite_visualization*/*.png"))
        assert composites == []
