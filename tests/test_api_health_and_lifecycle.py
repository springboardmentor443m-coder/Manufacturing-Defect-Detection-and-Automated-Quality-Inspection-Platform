"""Tests for Phase 5G /health, /ready, InFlightRequestTracker, and DB disposal safety."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import create_app
from src.api.worker_manager import InFlightRequestTracker
from src.core.config import Settings
from src.database import Base
from src.storage import LocalFileArtifactStore


class _AsyncSessionSyncBridge:
    def __init__(self, sync_session: Session) -> None:
        self._sync = sync_session

    async def execute(self, stmt: Any, *args: Any, **kwargs: Any) -> Any:
        return self._sync.execute(stmt, *args, **kwargs)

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


def test_liveness_and_readiness_endpoints_with_and_without_db(tmp_path: Path) -> None:
    # 1. With verified registry and DB query succeeding -> /health 200 and /ready 200
    app_ok = create_app(
        Settings(ARTIFACT_STORE_ROOT=tmp_path / "store1"),
        session_factory_override=_make_sqlite_session_factory(),
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store1"),
        verify_registry_on_startup=True,
        require_database=True,
    )
    with TestClient(app_ok) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["status"] == "ok"

        r = client.get("/ready")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "ready"
        assert body["dependencies"]["database"] == "ok"
        assert body["dependencies"]["model_registry"] == "ok"
        assert body["dependencies"]["worker_pool"]["shutting_down"] is False

    # 2. When DB SELECT 1 raises -> /health STILL 200, /ready returns 503 safely
    class _BrokenSession:
        async def execute(self, *_args: Any, **_kwargs: Any) -> Any:
            raise RuntimeError("secret postgresql://admin:secretpw@db:5432/prod refused")

        async def close(self) -> None:
            return None

    app_bad_db = create_app(
        Settings(ARTIFACT_STORE_ROOT=tmp_path / "store2"),
        session_factory_override=lambda: _BrokenSession(),
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store2"),
        verify_registry_on_startup=True,
        require_database=True,
    )
    with TestClient(app_bad_db) as client:
        assert client.get("/health").status_code == 200
        r_bad = client.get("/ready")
        assert r_bad.status_code == 503
        payload = r_bad.json()
        assert payload["status"] == "not_ready"
        assert payload["dependencies"]["database"] == "unavailable"
        # No secrets, URLs, or passwords leaked
        assert "secretpw" not in str(payload)
        assert "postgresql://" not in str(payload)


def test_inflight_request_tracker_waits_for_drain() -> None:
    async def _run() -> None:
        tracker = InFlightRequestTracker()
        assert tracker.active_count == 0
        assert await tracker.wait_for_drain(grace_period_sec=0.1) is True

        async def _holder() -> None:
            async with tracker.track():
                await asyncio.sleep(0.06)

        task = asyncio.create_task(_holder())
        await asyncio.sleep(0.01)
        assert tracker.active_count == 1
        assert await tracker.wait_for_drain(grace_period_sec=0.01) is False
        assert await tracker.wait_for_drain(grace_period_sec=1.0) is True
        await task
        assert tracker.active_count == 0

    asyncio.run(_run())
