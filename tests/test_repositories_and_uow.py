"""Focused tests for Phase 5D repositories and AsyncUnitOfWork using SQLAlchemy + stdlib sqlite3."""

from __future__ import annotations

import asyncio
import datetime
import uuid
from typing import Any

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from src.database import (
    ArtifactMetadataORM,
    AsyncUnitOfWork,
    Base,
    DuplicateEntityError,
    EntityNotFoundError,
    InspectionORM,
    InvalidPaginationError,
    ModelExecutionORM,
    QCDecisionORM,
    TransactionError,
)


class _AsyncSessionSyncBridge:
    """AsyncSession-compatible test adapter backed by a real SQLAlchemy Session on SQLite.

    Allows exercising real SQLAlchemy queries, joins/selectinload, constraints,
    flush, commit, rollback, and close semantics without installing aiosqlite.
    """

    def __init__(self, sync_session: Session) -> None:
        self._sync = sync_session
        self.closed = False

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
        self.closed = True
        self._sync.close()


def _make_sqlite_session_factory() -> tuple[Any, list[_AsyncSessionSyncBridge]]:
    engine = create_engine("sqlite:///:memory:", future=True)

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _conn_record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    sync_maker = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    created_bridges: list[_AsyncSessionSyncBridge] = []

    def _factory() -> _AsyncSessionSyncBridge:
        bridge = _AsyncSessionSyncBridge(sync_maker())
        created_bridges.append(bridge)
        return bridge

    return _factory, created_bridges


def test_uow_commit_repositories_eager_loading_and_filtering() -> None:
    session_factory, bridges = _make_sqlite_session_factory()

    async def _run() -> None:
        insp_id = uuid.uuid4()
        now = datetime.datetime.now(datetime.timezone.utc)

        async with AsyncUnitOfWork(session_factory) as uow:
            await uow.inspections.create(
                InspectionORM(
                    id=insp_id,
                    category="bottle",
                    execution_mode="dual",
                    lifecycle_status="COMPLETED",
                    created_at=now,
                    completed_at=now,
                    original_filename="part_01.png",
                    original_content_type="image/png",
                    original_size_bytes=2048,
                    original_image_sha256="c" * 64,
                    image_width=900,
                    image_height=900,
                    processed_width=256,
                    processed_height=256,
                    total_duration_ms=42.5,
                )
            )
            # Separate PatchCore and U-Net records (never averaged)
            await uow.model_executions.create(
                ModelExecutionORM(
                    inspection_id=insp_id,
                    category="bottle",
                    model_type="patchcore",
                    artifact_sha256="1" * 64,
                    model_protocol="protocol_b",
                    execution_status="SUCCEEDED",
                    score_space="unbounded_euclidean_knn_distance",
                    raw_anomaly_score=4.25,
                    calibrated_threshold=3.8991,
                    is_anomaly=True,
                    duration_ms=15.0,
                )
            )
            await uow.model_executions.create(
                ModelExecutionORM(
                    inspection_id=insp_id,
                    category="bottle",
                    model_type="unet",
                    artifact_sha256="2" * 64,
                    execution_status="SUCCEEDED",
                    score_space="sigmoid_pixel_probability",
                    calibrated_threshold=0.60,
                    has_defect_pixels=True,
                    component_count=1,
                    predicted_defect_pixels=320,
                    predicted_defect_area_pct=0.49,
                    max_probability=0.91,
                    mean_probability=0.02,
                    duration_ms=27.5,
                )
            )
            await uow.qc_decisions.create(
                QCDecisionORM(
                    inspection_id=insp_id,
                    category="bottle",
                    disposition="UNDECIDED",
                    operational_status="POLICY_UNCONFIGURED",
                    model_agreement="BOTH_DETECTED",
                    policy_version="1.0.0-unconfigured",
                    policy_configured=False,
                    approval_status="UNAPPROVED_PENDING_ORG_SPEC",
                    reason_codes=["PATCHCORE_ANOMALY_DETECTED", "QC_POLICY_UNCONFIGURED"],
                    evaluated_rule_ids=["rule_patchcore_evidence"],
                    triggered_rule_ids=["rule_patchcore_evidence"],
                    skipped_rule_ids=["bottle_acceptance_policy"],
                    explanation="Pending org tolerances",
                    warnings=["Unconfigured policy"],
                    evidence_summary={"category": "bottle"},
                    model_identities={"patchcore": {"protocol": "protocol_b"}},
                    decided_at=now,
                )
            )
            await uow.artifacts.register(
                ArtifactMetadataORM(
                    inspection_id=insp_id,
                    artifact_type="composite_visualization",
                    storage_key=f"{insp_id}/composite_visualization/abc123.png",
                    content_type="image/png",
                    size_bytes=4096,
                    sha256="d" * 64,
                )
            )

            # Nested re-entry rejected
            with pytest.raises(TransactionError):
                await uow.__aenter__()

        assert bridges[0].closed is True

        # Second inspection for filter & pagination testing
        insp2_id = uuid.uuid4()
        async with AsyncUnitOfWork(session_factory) as uow2:
            await uow2.inspections.create(
                InspectionORM(
                    id=insp2_id,
                    category="tile",
                    execution_mode="unet",
                    lifecycle_status="FAILED",
                    created_at=now + datetime.timedelta(seconds=5),
                    error_summary="Inference failed",
                )
            )

        # Read-only verification across repositories
        async with AsyncUnitOfWork(session_factory) as uow3:
            fetched = await uow3.inspections.get_by_id(insp_id, include_relations=True)
            assert fetched is not None
            assert len(fetched.model_executions) == 2
            assert {m.model_type for m in fetched.model_executions} == {"patchcore", "unet"}
            assert len(fetched.qc_decisions) == 1
            assert len(fetched.artifacts) == 1

            items, total = await uow3.inspections.list_inspections(
                category="bottle", lifecycle_status="COMPLETED", offset=0, limit=10
            )
            assert total == 1 and len(items) == 1 and items[0].id == insp_id

            execs = await uow3.model_executions.list_for_inspection(insp_id)
            assert len(execs) == 2

            latest_qc = await uow3.qc_decisions.get_latest_for_inspection(insp_id)
            assert latest_qc is not None and latest_qc.disposition == "UNDECIDED"

            arts = await uow3.artifacts.list_for_inspection(insp_id)
            assert len(arts) == 1

            # Missing record & invalid pagination checks
            assert await uow3.inspections.get_by_id(uuid.uuid4()) is None
            with pytest.raises(EntityNotFoundError):
                await uow3.inspections.get_by_id_or_raise(uuid.uuid4())
            with pytest.raises(InvalidPaginationError):
                await uow3.inspections.list_inspections(offset=-1, limit=10)
            with pytest.raises(InvalidPaginationError):
                await uow3.inspections.list_inspections(offset=0, limit=101)

    asyncio.run(_run())


def test_uow_rollback_on_exception_and_duplicate_constraint() -> None:
    session_factory, bridges = _make_sqlite_session_factory()

    async def _run() -> None:
        insp_id = uuid.uuid4()

        # Exception inside transaction rolls back parent inspection automatically
        with pytest.raises(RuntimeError, match="mid_tx_crash"):
            async with AsyncUnitOfWork(session_factory) as uow:
                await uow.inspections.create(
                    InspectionORM(
                        id=insp_id,
                        category="metal_nut",
                        execution_mode="patchcore",
                        lifecycle_status="PROCESSING",
                    )
                )
                raise RuntimeError("mid_tx_crash")

        assert bridges[0].closed is True

        async with AsyncUnitOfWork(session_factory) as uow_check:
            assert await uow_check.inspections.get_by_id(insp_id) is None

        # Duplicate model_type per inspection raises DuplicateEntityError
        async with AsyncUnitOfWork(session_factory) as uow_ok:
            await uow_ok.inspections.create(
                InspectionORM(
                    id=insp_id,
                    category="metal_nut",
                    execution_mode="patchcore",
                    lifecycle_status="COMPLETED",
                )
            )
            await uow_ok.model_executions.create(
                ModelExecutionORM(
                    inspection_id=insp_id,
                    category="metal_nut",
                    model_type="patchcore",
                    execution_status="SUCCEEDED",
                )
            )

        with pytest.raises(DuplicateEntityError):
            async with AsyncUnitOfWork(session_factory) as uow_dup:
                await uow_dup.model_executions.create(
                    ModelExecutionORM(
                        inspection_id=insp_id,
                        category="metal_nut",
                        model_type="patchcore",
                        execution_status="SUCCEEDED",
                    )
                )

    asyncio.run(_run())
