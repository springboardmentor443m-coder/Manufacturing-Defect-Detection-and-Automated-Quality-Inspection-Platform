"""Deterministic concurrency, timeout, cancellation, and shutdown tests (Phase 5E.1)."""

from __future__ import annotations

import asyncio
import io
import threading
import time
import uuid
from contextlib import ExitStack
from typing import Any, Dict, List, Optional

import httpx
import numpy as np
import pytest
from PIL import Image
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import create_app
from src.api.exceptions import InferenceTimeoutAPIError
from auth_test_helpers import authenticate_async_client
from src.api.worker_manager import InferenceWorkerManager, ServiceShuttingDownError
from src.core.config import Settings
from src.database import Base, InspectionORM
from src.inference.base import (
    PatchCoreRawOutput,
    RunnerPrediction,
    UNetRawOutput,
)
from src.inference.dispatcher import DispatchResult, InferenceDispatcher
from src.inference.registry import ModelRegistry
from src.storage import LocalFileArtifactStore


class _AsyncSessionSyncBridge:
    def __init__(self, sync_session: Session) -> None:
        self._sync = sync_session

    async def __aenter__(self) -> "_AsyncSessionSyncBridge":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        await self.close()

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
    Image.new("RGB", (w, h), (140, 110, 90)).save(buf, format="PNG")
    return buf.getvalue()


def _build_dispatch_result(category: str = "bottle", mode: str = "dual") -> DispatchResult:
    rgb = np.full((256, 256, 3), 120, dtype=np.uint8)
    amap = np.full((256, 256), 3.1, dtype=np.float32)
    prob = np.zeros((256, 256), dtype=np.float32)
    mask = np.zeros((256, 256), dtype=np.uint8)
    mask[20:40, 20:40] = 1
    prob[20:40, 20:40] = 0.92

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
        if mode in ("patchcore", "dual")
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
                max_probability=0.92,
                mean_probability=0.02,
                checkpoint_sha256="b" * 64,
            ),
        )
        if mode in ("unet", "dual")
        else None
    )

    return DispatchResult(
        category=category,
        mode=mode,
        protocol="protocol_b",
        status="COMPLETED",
        success=True,
        partial_failure=False,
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
        errors={},
        original_rgb=rgb,
    )


class _ControlledDispatcher:
    """Thread-safe test dispatcher with explicit gates, barriers, and peak tracking."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.active_now = 0
        self.peak_active = 0
        self.total_entries = 0
        self.total_exits = 0
        self.cleared = False
        self.per_call_gates: Dict[int, threading.Event] = {}
        self.per_call_entered: Dict[int, threading.Event] = {}
        self.per_call_exited: Dict[int, threading.Event] = {}
        self.per_call_errors: Dict[int, BaseException] = {}
        self.barrier: Optional[threading.Barrier] = None
        self.fixed_delay_sec: float = 0.0

    def clear_cache(self) -> None:
        self.cleared = True

    def dispatch(
        self,
        image: Any,
        category: str,
        *,
        mode: str = "dual",
        allow_partial_failure: bool = True,
    ) -> DispatchResult:
        with self._lock:
            self.total_entries += 1
            call_idx = self.total_entries
            self.active_now += 1
            if self.active_now > self.peak_active:
                self.peak_active = self.active_now
            entered_ev = self.per_call_entered.get(call_idx)
            gate_ev = self.per_call_gates.get(call_idx)
            exited_ev = self.per_call_exited.get(call_idx)
            err = self.per_call_errors.get(call_idx)
            barrier = self.barrier

        try:
            if entered_ev is not None:
                entered_ev.set()
            if barrier is not None:
                barrier.wait(timeout=5.0)
            if gate_ev is not None:
                gate_ev.wait(timeout=5.0)
            if self.fixed_delay_sec > 0.0:
                time.sleep(self.fixed_delay_sec)
            if err is not None:
                raise err
            return _build_dispatch_result(category=category, mode=mode)
        finally:
            with self._lock:
                self.active_now -= 1
                self.total_exits += 1
            if exited_ev is not None:
                exited_ev.set()


async def _wait_for_active_zero(
    manager: InferenceWorkerManager, *, timeout_sec: float = 5.0
) -> None:
    deadline = time.monotonic() + timeout_sec
    while manager.active_count > 0:
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"WorkerManager still had {manager.active_count} active worker(s)."
            )
        await asyncio.sleep(0.005)


async def _post_inspection(
    client: httpx.AsyncClient,
    *,
    category: str = "bottle",
    mode: str = "dual",
) -> httpx.Response:
    return await client.post(
        "/inspections",
        files={"image": ("sample.png", _png_bytes(), "image/png")},
        data={"category": category, "model_mode": mode},
    )


def _build_test_app(
    tmp_path: Any,
    dispatcher: Any,
    *,
    max_concurrent: int,
    timeout_sec: float,
    grace_period_sec: float = 5.0,
) -> tuple[Any, Any]:
    session_factory = _make_sqlite_session_factory()
    settings = Settings(
        ARTIFACT_STORE_ROOT=tmp_path / "store",
        MAX_CONCURRENT_INFERENCES=max_concurrent,
        INFERENCE_TIMEOUT_SEC=timeout_sec,
        SHUTDOWN_GRACE_PERIOD_SEC=grace_period_sec,
    )
    app = create_app(
        settings,
        session_factory_override=session_factory,
        dispatcher_override=dispatcher,
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store"),
        verify_registry_on_startup=False,
    )
    return app, session_factory


# ---------------------------------------------------------------------------
# Scenario 1: Bounded concurrency under normal load
# ---------------------------------------------------------------------------
def test_1_bounded_concurrency_under_normal_load(tmp_path: Any) -> None:
    async def _run() -> None:
        dispatcher = _ControlledDispatcher()
        dispatcher.barrier = threading.Barrier(2)
        app, _ = _build_test_app(
            tmp_path,
            dispatcher,
            max_concurrent=2,
            timeout_sec=5.0,
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                await authenticate_async_client(client)
                responses = await asyncio.gather(
                    *[_post_inspection(client) for _ in range(6)]
                )

            mgr: InferenceWorkerManager = app.state.container.worker_manager
            assert all(r.status_code == 201 for r in responses)
            assert dispatcher.total_entries == 6
            assert dispatcher.peak_active == 2
            assert mgr.peak_active_count == 2
            assert mgr.active_count == 0
            assert mgr.snapshot().total_completed == 6

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Scenario 2: Bounded concurrency after HTTP timeout (no over-subscription)
# ---------------------------------------------------------------------------
def test_2_timeout_retains_permit_and_prevents_oversubscription(tmp_path: Any) -> None:
    gate1 = threading.Event()
    entered1 = threading.Event()
    exited1 = threading.Event()

    async def _run() -> None:
        dispatcher = _ControlledDispatcher()
        dispatcher.per_call_entered[1] = entered1
        dispatcher.per_call_gates[1] = gate1
        dispatcher.per_call_exited[1] = exited1

        app, session_factory = _build_test_app(
            tmp_path,
            dispatcher,
            max_concurrent=1,
            timeout_sec=0.06,
        )
        async with app.router.lifespan_context(app):
            mgr: InferenceWorkerManager = app.state.container.worker_manager
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                await authenticate_async_client(client)
                r1 = await _post_inspection(client)
                assert r1.status_code == 504
                assert r1.json()["error_code"] == "ERR_INFERENCE_TIMEOUT"
                assert entered1.is_set()
                # Worker 1 still runs inside executor and retains its semaphore permit
                assert mgr.active_count == 1
                assert dispatcher.active_now == 1

                # Request 2 MUST NOT enter executor while Worker 1 still runs
                r2 = await _post_inspection(client)
                assert r2.status_code == 504
                assert r2.json()["error_code"] == "ERR_INFERENCE_TIMEOUT"
                assert dispatcher.total_entries == 1
                assert dispatcher.peak_active == 1

                # Verify DB has 1 FAILED inspection for Request 1 (and 1 FAILED for Request 2)
                async with session_factory() as session:
                    rows = (await session.execute(select(InspectionORM))).scalars().all()
                    assert len(rows) == 2
                    assert all(row.lifecycle_status == "FAILED" for row in rows)

                gate1.set()
                assert await asyncio.to_thread(exited1.wait, 5.0)
                await _wait_for_active_zero(mgr)
                assert mgr.peak_active_count == 1

    try:
        asyncio.run(_run())
    finally:
        gate1.set()


# ---------------------------------------------------------------------------
# Scenario 3: Permit recovery after timed-out worker completes
# ---------------------------------------------------------------------------
def test_3_permit_recovery_after_timed_out_worker_completes(tmp_path: Any) -> None:
    gate1 = threading.Event()
    entered1 = threading.Event()
    exited1 = threading.Event()

    async def _run() -> None:
        dispatcher = _ControlledDispatcher()
        dispatcher.per_call_entered[1] = entered1
        dispatcher.per_call_gates[1] = gate1
        dispatcher.per_call_exited[1] = exited1

        app, _ = _build_test_app(
            tmp_path,
            dispatcher,
            max_concurrent=1,
            timeout_sec=0.06,
        )
        async with app.router.lifespan_context(app):
            mgr: InferenceWorkerManager = app.state.container.worker_manager
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                await authenticate_async_client(client)
                r1 = await _post_inspection(client)
                assert r1.status_code == 504
                assert mgr.active_count == 1

                # Release timed-out worker and wait for permit to recover
                gate1.set()
                assert await asyncio.to_thread(exited1.wait, 5.0)
                await _wait_for_active_zero(mgr)

                # Subsequent request recovers the permit and succeeds
                r2 = await _post_inspection(client)
                assert r2.status_code == 201
                assert r2.json()["lifecycle_status"] == "COMPLETED"
                assert mgr.active_count == 0
                assert mgr.peak_active_count == 1

    try:
        asyncio.run(_run())
    finally:
        gate1.set()


# ---------------------------------------------------------------------------
# Scenario 4: Late worker completion must NOT mutate DB or write visual artifacts
# ---------------------------------------------------------------------------
def test_4_late_worker_completion_does_not_mutate_state_after_timeout(
    tmp_path: Any,
) -> None:
    gate1 = threading.Event()
    exited1 = threading.Event()

    async def _run() -> None:
        dispatcher = _ControlledDispatcher()
        dispatcher.per_call_gates[1] = gate1
        dispatcher.per_call_exited[1] = exited1

        app, session_factory = _build_test_app(
            tmp_path,
            dispatcher,
            max_concurrent=1,
            timeout_sec=0.05,
        )
        async with app.router.lifespan_context(app):
            mgr: InferenceWorkerManager = app.state.container.worker_manager
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                await authenticate_async_client(client)
                r1 = await _post_inspection(client)
                assert r1.status_code == 504

                async with session_factory() as session:
                    insp = (await session.execute(select(InspectionORM))).scalar_one()
                    insp_id = insp.id
                    assert insp.lifecycle_status == "FAILED"

                # Unblock worker AFTER HTTP timeout; wait for thread to finish & callback to settle
                gate1.set()
                assert await asyncio.to_thread(exited1.wait, 5.0)
                await _wait_for_active_zero(mgr)
                await asyncio.sleep(0.02)

                # Verify GET /inspections/{id} still shows FAILED with zero QC/executions/visual artifacts
                detail = await client.get(f"/inspections/{insp_id}")
                assert detail.status_code == 200
                body = detail.json()
                assert body["lifecycle_status"] == "FAILED"
                assert body["model_executions"] == []
                assert body["qc_decision"] is None
                artifact_types = {a["artifact_type"] for a in body["artifacts"]}
                assert artifact_types == {"original_image"}

                # Confirm overlay endpoint sees NO visual overlays persisted
                overlay = await client.get(
                    f"/inspections/{insp_id}/overlay",
                    params={"artifact_type": "composite_visualization"},
                )
                assert overlay.status_code == 404

    try:
        asyncio.run(_run())
    finally:
        gate1.set()


# ---------------------------------------------------------------------------
# Scenario 5: Cancellation / client disconnect safety
# ---------------------------------------------------------------------------
def test_5_cancellation_and_client_disconnect_safety(tmp_path: Any) -> None:
    gate1 = threading.Event()
    entered1 = threading.Event()
    exited1 = threading.Event()

    async def _run() -> None:
        dispatcher = _ControlledDispatcher()
        dispatcher.per_call_entered[1] = entered1
        dispatcher.per_call_gates[1] = gate1
        dispatcher.per_call_exited[1] = exited1

        app, session_factory = _build_test_app(
            tmp_path,
            dispatcher,
            max_concurrent=1,
            timeout_sec=5.0,
        )
        async with app.router.lifespan_context(app):
            mgr: InferenceWorkerManager = app.state.container.worker_manager
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                await authenticate_async_client(client)
                task1 = asyncio.create_task(_post_inspection(client))
                assert await asyncio.to_thread(entered1.wait, 5.0)

                # Simulate client disconnect / task cancellation mid-inference
                task1.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task1

                # Worker 1 must still hold the concurrency permit
                assert mgr.active_count == 1
                async with session_factory() as session:
                    insp1 = (await session.execute(select(InspectionORM))).scalar_one()
                    assert insp1.lifecycle_status == "FAILED"
                    assert "cancelled" in (insp1.error_summary or "").lower()

                # Start Request 2 while Worker 1 is still active: must queue cleanly
                task2 = asyncio.create_task(_post_inspection(client))
                await asyncio.sleep(0.05)
                assert dispatcher.total_entries == 1
                assert dispatcher.peak_active == 1

                # Unblock Worker 1 -> Request 2 proceeds and completes cleanly
                gate1.set()
                assert await asyncio.to_thread(exited1.wait, 5.0)
                r2 = await task2
                assert r2.status_code == 201
                assert dispatcher.total_entries == 2
                assert dispatcher.peak_active == 1
                assert mgr.active_count == 0

    try:
        asyncio.run(_run())
    finally:
        gate1.set()


# ---------------------------------------------------------------------------
# Scenario 6: Worker exception releases permit cleanly
# ---------------------------------------------------------------------------
def test_6_worker_exception_releases_permit_cleanly(tmp_path: Any) -> None:
    async def _run() -> None:
        dispatcher = _ControlledDispatcher()
        dispatcher.per_call_errors[1] = RuntimeError("synthetic_worker_boom")

        app, session_factory = _build_test_app(
            tmp_path,
            dispatcher,
            max_concurrent=1,
            timeout_sec=5.0,
        )
        async with app.router.lifespan_context(app):
            mgr: InferenceWorkerManager = app.state.container.worker_manager
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                base_url="http://testserver",
            ) as client:
                await authenticate_async_client(client)
                r1 = await _post_inspection(client)
                assert r1.status_code == 500
                await _wait_for_active_zero(mgr)
                assert mgr.snapshot().total_failed == 1

                async with session_factory() as session:
                    rows = (await session.execute(select(InspectionORM))).scalars().all()
                    assert len(rows) == 1
                    assert rows[0].lifecycle_status == "FAILED"

                # Permit cleanly recovered for next request
                r2 = await _post_inspection(client)
                assert r2.status_code == 201
                assert mgr.active_count == 0

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Scenario 7: Dual mode executes PatchCore + U-Net sequentially in 1 slot
# ---------------------------------------------------------------------------
def test_7_dual_mode_runs_sequentially_in_single_slot(tmp_path: Any) -> None:
    trace: List[tuple[str, str, int]] = []

    class _SpyPatchCoreRunner:
        def __init__(self, template: DispatchResult) -> None:
            self._template = template

        def is_loaded(self, category: str) -> bool:
            return True

        def load(self, category: str) -> None:
            return None

        def unload(self, category: str) -> None:
            return None

        def unload_all(self) -> None:
            return None

        def predict(self, prepared: Any, category: str) -> RunnerPrediction:
            tid = threading.get_ident()
            trace.append(("patchcore", "start", tid))
            time.sleep(0.01)
            trace.append(("patchcore", "end", tid))
            assert self._template.patchcore_prediction is not None
            return self._template.patchcore_prediction

    class _SpyUNetRunner:
        def __init__(self, template: DispatchResult) -> None:
            self._template = template

        def is_loaded(self, category: str) -> bool:
            return True

        def load(self, category: str) -> None:
            return None

        def unload(self, category: str) -> None:
            return None

        def unload_all(self) -> None:
            return None

        def predict(self, prepared: Any, category: str) -> RunnerPrediction:
            tid = threading.get_ident()
            trace.append(("unet", "start", tid))
            time.sleep(0.01)
            trace.append(("unet", "end", tid))
            assert self._template.unet_prediction is not None
            return self._template.unet_prediction

    async def _run() -> None:
        settings = Settings(
            ARTIFACT_STORE_ROOT=tmp_path / "store",
            MAX_CONCURRENT_INFERENCES=1,
            INFERENCE_TIMEOUT_SEC=5.0,
        )
        registry = ModelRegistry.from_settings(settings)
        template = _build_dispatch_result(category="bottle", mode="dual")
        real_dispatcher = InferenceDispatcher(
            registry=registry,
            device="cpu",
            patchcore_runner=_SpyPatchCoreRunner(template),  # type: ignore[arg-type]
            unet_runner=_SpyUNetRunner(template),  # type: ignore[arg-type]
        )
        app = create_app(
            settings,
            session_factory_override=_make_sqlite_session_factory(),
            registry_override=registry,
            dispatcher_override=real_dispatcher,
            artifact_store_override=LocalFileArtifactStore(tmp_path / "store"),
            verify_registry_on_startup=False,
        )
        async with app.router.lifespan_context(app):
            mgr: InferenceWorkerManager = app.state.container.worker_manager
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                await authenticate_async_client(client)
                r = await _post_inspection(client, mode="dual")
                assert r.status_code == 201
                assert mgr.peak_active_count == 1
                assert mgr.snapshot().total_submitted == 1
                assert mgr.active_count == 0

        assert len(trace) == 4
        assert [(t[0], t[1]) for t in trace] == [
            ("patchcore", "start"),
            ("patchcore", "end"),
            ("unet", "start"),
            ("unet", "end"),
        ]
        # Both runners execute sequentially on the exact same worker thread
        assert len({t[2] for t in trace}) == 1

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# Scenario 8: Queue timeout when all workers are busy never enters executor
# ---------------------------------------------------------------------------
def test_8_queue_timeout_when_workers_busy_never_enters_executor(tmp_path: Any) -> None:
    gate1 = threading.Event()
    entered1 = threading.Event()
    exited1 = threading.Event()

    async def _run() -> None:
        dispatcher = _ControlledDispatcher()
        dispatcher.per_call_entered[1] = entered1
        dispatcher.per_call_gates[1] = gate1
        dispatcher.per_call_exited[1] = exited1

        app, _ = _build_test_app(
            tmp_path,
            dispatcher,
            max_concurrent=1,
            timeout_sec=0.06,
        )
        async with app.router.lifespan_context(app):
            mgr: InferenceWorkerManager = app.state.container.worker_manager
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app),
                base_url="http://testserver",
            ) as client:
                await authenticate_async_client(client)
                t1 = asyncio.create_task(_post_inspection(client))
                assert await asyncio.to_thread(entered1.wait, 5.0)

                # Queued Request 2 expires waiting for permit without entering executor
                r2 = await _post_inspection(client)
                assert r2.status_code == 504
                assert r2.json()["error_code"] == "ERR_INFERENCE_TIMEOUT"

                r1 = await t1
                assert r1.status_code == 504

            gate1.set()
            assert await asyncio.to_thread(exited1.wait, 5.0)
            await _wait_for_active_zero(mgr)
            # Only Request 1 ever entered dispatcher; queued Request 2 did not!
            assert dispatcher.total_entries == 1

    try:
        asyncio.run(_run())
    finally:
        gate1.set()


# ---------------------------------------------------------------------------
# Scenario 9: Graceful shutdown behavior (clean drain vs grace expiry)
# ---------------------------------------------------------------------------
def test_9_graceful_shutdown_drain_and_grace_expiry(tmp_path: Any) -> None:
    # Part A: Active worker finishes within grace period -> clean drain + cache clear
    gate_a = threading.Event()
    entered_a = threading.Event()
    exited_a = threading.Event()

    async def _run_clean_drain() -> None:
        dispatcher = _ControlledDispatcher()
        dispatcher.per_call_entered[1] = entered_a
        dispatcher.per_call_gates[1] = gate_a
        dispatcher.per_call_exited[1] = exited_a

        app, _ = _build_test_app(
            tmp_path / "clean",
            dispatcher,
            max_concurrent=2,
            timeout_sec=5.0,
            grace_period_sec=2.0,
        )
        lifespan_cm = app.router.lifespan_context(app)
        await lifespan_cm.__aenter__()
        mgr: InferenceWorkerManager = app.state.container.worker_manager

        with ExitStack():
            task1 = asyncio.create_task(
                mgr.submit_and_wait(
                    dispatcher.dispatch, b"", "bottle", timeout_sec=5.0, inspection_id="a1"
                )
            )
            assert await asyncio.to_thread(entered_a.wait, 5.0)

            # Begin lifespan exit concurrently while Worker 1 is still active
            exit_task = asyncio.create_task(lifespan_cm.__aexit__(None, None, None))
            await asyncio.sleep(0.03)

            # New work rejected immediately during shutdown with 503 ERR_SERVICE_SHUTTING_DOWN
            with pytest.raises(ServiceShuttingDownError) as exc_info:
                await mgr.submit_and_wait(
                    dispatcher.dispatch, b"", "bottle", timeout_sec=1.0, inspection_id="a2"
                )
            assert exc_info.value.status_code == 503
            assert exc_info.value.error_code == "ERR_SERVICE_SHUTTING_DOWN"
            # Dispatcher cache is NOT cleared while Worker 1 still runs
            assert dispatcher.cleared is False

            gate_a.set()
            res = await task1
            assert res.status == "COMPLETED"
            await exit_task
            assert dispatcher.cleared is True
            assert app.state.container.is_ready is False

    # Part B: Hung worker exceeds grace period -> bounded exit, cache clear skipped
    gate_b = threading.Event()
    entered_b = threading.Event()

    async def _run_grace_expiry() -> None:
        dispatcher = _ControlledDispatcher()
        dispatcher.per_call_entered[1] = entered_b
        dispatcher.per_call_gates[1] = gate_b

        app, _ = _build_test_app(
            tmp_path / "expire",
            dispatcher,
            max_concurrent=1,
            timeout_sec=5.0,
            grace_period_sec=0.05,
        )
        lifespan_cm = app.router.lifespan_context(app)
        await lifespan_cm.__aenter__()
        mgr: InferenceWorkerManager = app.state.container.worker_manager

        worker_task = asyncio.create_task(
            mgr.submit_and_wait(
                dispatcher.dispatch, b"", "bottle", timeout_sec=5.0, inspection_id="b1"
            )
        )
        assert await asyncio.to_thread(entered_b.wait, 5.0)

        t0 = time.monotonic()
        await lifespan_cm.__aexit__(None, None, None)
        elapsed = time.monotonic() - t0
        assert elapsed < 0.8
        # Dispatcher cache must NOT be cleared while native worker still runs
        assert dispatcher.cleared is False
        assert app.state.container.is_ready is False

        gate_b.set()
        await worker_task

    try:
        asyncio.run(_run_clean_drain())
        asyncio.run(_run_grace_expiry())
    finally:
        gate_a.set()
        gate_b.set()


# ---------------------------------------------------------------------------
# Scenario 10: Repeated concurrency & race stress test
# ---------------------------------------------------------------------------
def test_10_repeated_concurrency_race_stress(tmp_path: Any) -> None:
    async def _run_round(round_idx: int) -> None:
        max_workers = 2
        mgr = InferenceWorkerManager(max_workers=max_workers)
        lock = threading.Lock()
        active_now = 0
        peak_now = 0

        def _work(mode: str, delay_sec: float) -> str:
            nonlocal active_now, peak_now
            with lock:
                active_now += 1
                if active_now > peak_now:
                    peak_now = active_now
            try:
                time.sleep(delay_sec)
                if mode == "fail":
                    raise ValueError(f"boom-{round_idx}")
                return "ok"
            finally:
                with lock:
                    active_now -= 1

        async def _submit(kind: str, idx: int) -> str:
            if kind == "fast":
                return await mgr.submit_and_wait(
                    _work, "ok", 0.005, timeout_sec=2.0, inspection_id=f"{round_idx}-{idx}"
                )
            if kind == "timeout":
                try:
                    await mgr.submit_and_wait(
                        _work, "ok", 0.05, timeout_sec=0.015, inspection_id=f"{round_idx}-{idx}"
                    )
                    return "ok"
                except InferenceTimeoutAPIError:
                    return "timeout"
            if kind == "fail":
                try:
                    await mgr.submit_and_wait(
                        _work, "fail", 0.005, timeout_sec=2.0, inspection_id=f"{round_idx}-{idx}"
                    )
                    return "ok"
                except ValueError:
                    return "failed"
            # cancel
            task = asyncio.create_task(
                mgr.submit_and_wait(
                    _work, "ok", 0.04, timeout_sec=2.0, inspection_id=f"{round_idx}-{idx}"
                )
            )
            await asyncio.sleep(0.008)
            task.cancel()
            try:
                await task
                return "ok"
            except asyncio.CancelledError:
                return "cancelled"

        work_mix = ["fast", "timeout", "fail", "cancel", "fast", "timeout", "fail", "fast"]
        results = await asyncio.gather(
            *[_submit(kind, idx) for idx, kind in enumerate(work_mix)]
        )
        assert len(results) == len(work_mix)

        drained = await mgr.shutdown(grace_period_sec=2.0)
        assert drained is True
        snap = mgr.snapshot()
        assert peak_now <= max_workers
        assert snap.peak_active_count <= max_workers
        assert snap.active_count == 0
        assert snap.total_completed + snap.total_failed == snap.total_submitted

    async def _run_all() -> None:
        for r in range(10):
            await _run_round(r)

    asyncio.run(_run_all())
