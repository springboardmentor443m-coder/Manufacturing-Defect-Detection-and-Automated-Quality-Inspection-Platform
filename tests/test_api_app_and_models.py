"""Focused tests for FastAPI app factory, lifespan, middleware, error handling, and GET /models."""

from __future__ import annotations

import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.api import create_app
from src.api.dependencies import get_inspection_service, require_authenticated_user
from src.core.config import Settings
from auth_test_helpers import fake_authenticated_context
from src.inference.registry import ArtifactIntegrityError, ModelRegistry
from src.storage import LocalFileArtifactStore

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_importing_api_main_has_zero_db_weights_or_dir_side_effects(tmp_path: Path) -> None:
    store_dir = tmp_path / "should_not_exist"
    code = "\n".join(
        [
            "import os, torch",
            "import sqlalchemy.ext.asyncio as sa_async",
            "def _forbid_engine(*a, **kw):",
            "    raise AssertionError('DB engine must not initialize on import')",
            "def _forbid_load(*a, **kw):",
            "    raise AssertionError('Model weights must not load on import')",
            "sa_async.create_async_engine = _forbid_engine",
            "torch.load = _forbid_load",
            "os.environ['DATABASE_URL'] = 'postgresql+asyncpg://u:p@localhost:5432/db'",
            f"os.environ['ARTIFACT_STORE_ROOT'] = r'{store_dir}'",
            "import src.api.main",
            f"assert not os.path.exists(r'{store_dir}'), 'Importing src.api.main must not create folders'",
        ]
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_lifespan_shutdown_cleanup_and_request_id_middleware(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    events: list[str] = []

    class _FakeDispatcher:
        def clear_cache(self) -> None:
            events.append("dispatcher_cleared")

    app = create_app(
        Settings(ARTIFACT_STORE_ROOT=tmp_path / "store"),
        dispatcher_override=_FakeDispatcher(),  # type: ignore[arg-type]
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store"),
        verify_registry_on_startup=False,
    )

    with TestClient(app) as client:
        assert app.state.container.is_ready is True
        # Propagates valid request ID
        r1 = client.get("/models", headers={"X-Request-ID": "req-12345678-abc"})
        assert r1.status_code == 200
        assert r1.headers["X-Request-ID"] == "req-12345678-abc"

        # Invalid request ID is replaced by generated UUID
        r2 = client.get("/models", headers={"X-Request-ID": "bad\nheader!!"})
        assert r2.status_code == 200
        assert r2.headers["X-Request-ID"] != "bad\nheader!!"
        uuid.UUID(r2.headers["X-Request-ID"])

    assert "dispatcher_cleared" in events
    assert app.state.container.is_ready is False


def test_models_catalog_endpoint_real_and_verification_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(ARTIFACT_STORE_ROOT=tmp_path / "store")
    app = create_app(
        settings,
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store"),
        verify_registry_on_startup=True,
    )

    with TestClient(app) as client:
        resp = client.get("/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["active_protocol"] == "protocol_b"
        cats = {c["category"]: c for c in data["categories"]}
        assert set(cats.keys()) == {"bottle", "metal_nut", "tile"}
        assert cats["bottle"]["patchcore"]["verified"] is True
        assert cats["bottle"]["patchcore"]["score_space"] == "unbounded_euclidean_knn_distance"
        assert cats["bottle"]["unet"]["verified"] is True
        assert cats["bottle"]["unet"]["calibrated_threshold"] == pytest.approx(0.60)
        assert "artifacts/" not in str(data)

        # Simulate corrupted artifact detection: no fabricated availability
        reg: ModelRegistry = app.state.container.registry
        orig_verify = reg.verify_category

        def _fail_bottle(cat: str):
            if cat == "bottle":
                raise ArtifactIntegrityError("tampered-sha")
            return orig_verify(cat)

        monkeypatch.setattr(reg, "verify_category", _fail_bottle)
        resp_fail = client.get("/models")
        assert resp_fail.status_code == 200
        cats_fail = {c["category"]: c for c in resp_fail.json()["categories"]}
        assert cats_fail["bottle"]["patchcore"]["available"] is False
        assert cats_fail["bottle"]["patchcore"]["verified"] is False
        assert cats_fail["bottle"]["supported_modes"] == []
        assert cats_fail["tile"]["patchcore"]["verified"] is True


def test_error_envelope_hides_secrets_and_supports_dependency_overrides(
    tmp_path: Path,
) -> None:
    app = create_app(
        Settings(ARTIFACT_STORE_ROOT=tmp_path / "store"),
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store"),
        verify_registry_on_startup=False,
    )

    class _ExplodingService:
        async def get_inspection(self, inspection_id: uuid.UUID) -> Any:
            raise RuntimeError("boom: internal secret trace postgresql://u:pw@host/db")

    app.dependency_overrides[get_inspection_service] = lambda: _ExplodingService()
    app.dependency_overrides[require_authenticated_user] = fake_authenticated_context

    with TestClient(app, raise_server_exceptions=False) as client:
        r_500 = client.get(f"/inspections/{uuid.uuid4()}")
        assert r_500.status_code == 500
        payload = r_500.json()
        assert set(payload.keys()) == {"error_code", "message", "request_id", "details"}
        assert payload["error_code"] == "ERR_INTERNAL_SERVER_ERROR"
        assert "postgresql://" not in str(payload)
        assert "traceback" not in str(payload).lower()

        # Unknown route still conforms to ErrorResponse
        r_404 = client.get("/nonexistent-route")
        assert r_404.status_code == 404
        assert r_404.json()["error_code"] == "ERR_HTTP_404"


def test_cors_allows_local_vite_origin_and_exposes_correlation_headers(
    tmp_path: Path,
) -> None:
    app = create_app(
        Settings(ARTIFACT_STORE_ROOT=tmp_path / "store"),
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store"),
        verify_registry_on_startup=False,
    )

    with TestClient(app) as client:
        preflight = client.options(
            "/inspections",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "X-Request-ID, X-CSRF-Token",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "http://localhost:5173"
        assert preflight.headers.get("access-control-allow-credentials") == "true"

        resp = client.get("/models", headers={"Origin": "http://localhost:5173"})
        assert resp.status_code == 200
        assert resp.headers.get("access-control-allow-origin") == "http://localhost:5173"
        exposed = (resp.headers.get("access-control-expose-headers") or "").lower()
        assert "x-request-id" in exposed
        assert "x-artifact-sha256" in exposed
        assert "x-artifact-type" in exposed
