"""Focused tests for GET /analytics/overview aggregation, filtering, and error states."""

from __future__ import annotations

import datetime
import io
import uuid
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import create_app
from src.api.dependencies import require_authenticated_user
from src.core.config import Settings
from auth_test_helpers import authenticate_sync_client, fake_authenticated_context
from src.database import AsyncUnitOfWork, Base, InspectionORM, QCDecisionORM
from src.storage import LocalFileArtifactStore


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


def test_analytics_overview_empty_populated_and_filters(tmp_path: Path) -> None:
    session_factory = _make_sqlite_session_factory()
    app = create_app(
        Settings(ARTIFACT_STORE_ROOT=tmp_path / "store"),
        session_factory_override=session_factory,
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store"),
        verify_registry_on_startup=False,
    )

    with TestClient(app) as client:
        authenticate_sync_client(client)
        # 1. Empty DB
        r_empty = client.get("/analytics/overview")
        assert r_empty.status_code == 200
        d0 = r_empty.json()
        assert d0["total_inspections"] == 0
        assert d0["counts_by_qc_disposition"] == {}

        # Invalid filters rejected cleanly
        assert client.get("/analytics/overview?category=gear").status_code == 422
        assert (
            client.get(
                "/analytics/overview?start_date=2026-12-10T00:00:00Z&end_date=2026-12-01T00:00:00Z"
            ).status_code
            == 422
        )

        # Seed two inspections with SQL records directly
        import asyncio

        t1 = datetime.datetime(2026, 12, 1, 10, 0, tzinfo=datetime.timezone.utc)
        t2 = datetime.datetime(2026, 12, 5, 10, 0, tzinfo=datetime.timezone.utc)

        async def _seed() -> None:
            id1, id2 = uuid.uuid4(), uuid.uuid4()
            async with AsyncUnitOfWork(session_factory) as uow:
                await uow.inspections.create(
                    InspectionORM(
                        id=id1,
                        category="bottle",
                        execution_mode="dual",
                        lifecycle_status="COMPLETED",
                        created_at=t1,
                    )
                )
                await uow.qc_decisions.create(
                    QCDecisionORM(
                        inspection_id=id1,
                        category="bottle",
                        disposition="REVIEW",
                        operational_status="DECISION_PRODUCED",
                        model_agreement="PATCHCORE_ONLY_ANOMALY",
                        policy_version="1.0",
                        policy_configured=True,
                        approval_status="SYNTHETIC_TEST_POLICY",
                        reason_codes=["MODEL_DISAGREEMENT"],
                        evaluated_rule_ids=["r1"],
                        triggered_rule_ids=["r1"],
                        skipped_rule_ids=[],
                        explanation="Disagreement",
                        warnings=[],
                        evidence_summary={},
                        model_identities={},
                        decided_at=t1,
                    )
                )
                await uow.inspections.create(
                    InspectionORM(
                        id=id2,
                        category="tile",
                        execution_mode="unet",
                        lifecycle_status="FAILED",
                        created_at=t2,
                    )
                )

        asyncio.run(_seed())

        r_all = client.get("/analytics/overview")
        assert r_all.status_code == 200
        body = r_all.json()
        assert body["total_inspections"] == 2
        assert body["completed_inspections"] == 1
        assert body["failed_inspections"] == 1
        assert body["counts_by_category"] == {"bottle": 1, "tile": 1}
        assert body["counts_by_qc_disposition"] == {"REVIEW": 1}
        assert body["counts_by_model_mode"] == {"dual": 1, "unet": 1}

        # Category filter
        r_bottle = client.get("/analytics/overview?category=bottle")
        assert r_bottle.status_code == 200 and r_bottle.json()["total_inspections"] == 1

        # Date range filter selecting only tile record
        r_date = client.get("/analytics/overview?start_date=2026-12-03T00:00:00Z")
        assert r_date.status_code == 200
        assert r_date.json()["counts_by_category"] == {"tile": 1}


def test_analytics_returns_503_when_database_unavailable(tmp_path: Path) -> None:
    app = create_app(
        Settings(ARTIFACT_STORE_ROOT=tmp_path / "store"),
        session_factory_override=None,
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store"),
        verify_registry_on_startup=False,
    )
    app.dependency_overrides[require_authenticated_user] = fake_authenticated_context
    with TestClient(app) as client:
        r = client.get("/analytics/overview")
        assert r.status_code == 503
        assert r.json()["error_code"] == "ERR_DATABASE_UNAVAILABLE"
