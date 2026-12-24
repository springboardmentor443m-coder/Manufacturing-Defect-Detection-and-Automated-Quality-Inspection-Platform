"""VisionInspect AI — Bounded Inference Worker Lifecycle Manager.

Guarantees that the number of concurrently running synchronous inference executions
never exceeds `MAX_CONCURRENT_INFERENCES`, even across HTTP timeouts, client
disconnects, coroutine cancellations, or worker exceptions.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Dict, Optional, Tuple, TypeVar

from fastapi import status

from src.api.exceptions import APIServiceError, InferenceTimeoutAPIError

logger = logging.getLogger("visioninspect.api.worker_manager")

T = TypeVar("T")


@dataclass(frozen=True)
class WorkerSnapshot:
    """Point-in-time introspection view of active and cumulative worker state."""

    max_workers: int
    active_count: int
    peak_active_count: int
    total_submitted: int
    total_completed: int
    total_timed_out: int
    total_cancelled: int
    total_failed: int
    shutting_down: bool
    active_worker_ids: Tuple[str, ...]


@dataclass
class _ActiveWorkerEntry:
    worker_id: str
    inspection_id: str
    future: concurrent.futures.Future[Any]
    submitted_at: float
    done_handled: bool = False


class ServiceShuttingDownError(APIServiceError):
    """Raised when new inference work is submitted after shutdown begins."""

    def __init__(self) -> None:
        super().__init__(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="ERR_SERVICE_SHUTTING_DOWN",
            message="Inference service is shutting down and not accepting new inspections.",
        )


class InFlightRequestTracker:
    """Tracks in-flight inspection orchestration scopes before DB pool disposal."""

    def __init__(self) -> None:
        self._active_count: int = 0
        self._idle_event: Optional[asyncio.Event] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None

    def _get_event(self) -> asyncio.Event:
        loop = asyncio.get_running_loop()
        if self._idle_event is None or self._loop is not loop:
            self._loop = loop
            self._idle_event = asyncio.Event()
            if self._active_count == 0:
                self._idle_event.set()
        return self._idle_event

    @property
    def active_count(self) -> int:
        return self._active_count

    @asynccontextmanager
    async def track(self) -> AsyncIterator[None]:
        ev = self._get_event()
        self._active_count += 1
        ev.clear()
        try:
            yield
        finally:
            self._active_count = max(0, self._active_count - 1)
            if self._active_count == 0:
                ev.set()

    async def wait_for_drain(self, *, grace_period_sec: float = 10.0) -> bool:
        if self._active_count == 0:
            return True
        ev = self._get_event()
        try:
            await asyncio.wait_for(ev.wait(), timeout=max(0.0, float(grace_period_sec)))
            return True
        except asyncio.TimeoutError:
            return self._active_count == 0


class InferenceWorkerManager:
    """Manages bounded synchronous inference workers decoupled from HTTP wait futures.

    Safety invariants:
    1. A semaphore permit (`max_workers`) is acquired *before* submitting work to a
       dedicated fixed-size `ThreadPoolExecutor(max_workers=max_workers)`.
    2. HTTP request handlers await an isolated `asyncio.Future` waiter rather than the
       underlying `concurrent.futures.Future` directly. When `asyncio.wait_for` times
       out or the HTTP request is cancelled, only the waiter is cancelled; the executor
       future and native worker thread continue uncorrupted.
    3. Permits and active-worker registrations are released *exactly once* from the
       `concurrent.futures.Future` done callback upon genuine thread completion — never
       early on HTTP timeout or cancellation.
    4. Exceptions raised by abandoned workers are observed inside the done callback so
       no unhandled future exception warnings leak.
    """

    def __init__(self, *, max_workers: int) -> None:
        if max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers}.")
        self._max_workers = int(max_workers)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._max_workers,
            thread_name_prefix="vi-infer",
        )
        self._lock = threading.Lock()
        self._active_workers: Dict[str, _ActiveWorkerEntry] = {}
        self._shutting_down: bool = False
        self._idle_condition = threading.Condition(self._lock)

        # Lazily bound to the running event loop on first async operation / warmup
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._semaphore: Optional[asyncio.Semaphore] = None

        self._peak_active: int = 0
        self._total_submitted: int = 0
        self._total_completed: int = 0
        self._total_timed_out: int = 0
        self._total_cancelled: int = 0
        self._total_failed: int = 0

    def _ensure_loop_primitives(self) -> Tuple[asyncio.AbstractEventLoop, asyncio.Semaphore]:
        loop = asyncio.get_running_loop()
        if self._semaphore is None or self._loop is not loop:
            self._loop = loop
            self._semaphore = asyncio.Semaphore(self._max_workers)
        return loop, self._semaphore

    @property
    def max_workers(self) -> int:
        return self._max_workers

    @property
    def active_count(self) -> int:
        with self._lock:
            return len(self._active_workers)

    @property
    def peak_active_count(self) -> int:
        with self._lock:
            return self._peak_active

    @property
    def is_shutting_down(self) -> bool:
        with self._lock:
            return self._shutting_down

    def snapshot(self) -> WorkerSnapshot:
        """Returns immutable concurrency state snapshot safe for introspection and tests."""
        with self._lock:
            return WorkerSnapshot(
                max_workers=self._max_workers,
                active_count=len(self._active_workers),
                peak_active_count=self._peak_active,
                total_submitted=self._total_submitted,
                total_completed=self._total_completed,
                total_timed_out=self._total_timed_out,
                total_cancelled=self._total_cancelled,
                total_failed=self._total_failed,
                shutting_down=self._shutting_down,
                active_worker_ids=tuple(self._active_workers.keys()),
            )

    async def submit_and_wait(
        self,
        fn: Callable[..., T],
        *args: Any,
        timeout_sec: float,
        inspection_id: str = "-",
        **kwargs: Any,
    ) -> T:
        """Executes `fn` under bounded capacity without leaking permits on timeout/cancel."""
        if timeout_sec <= 0.0:
            raise InferenceTimeoutAPIError(timeout_sec)

        loop, sem = self._ensure_loop_primitives()
        if self.is_shutting_down:
            raise ServiceShuttingDownError()

        deadline = time.monotonic() + float(timeout_sec)

        # 1. Acquire permit first (bounded wait so queued requests also respect total SLA)
        remaining_acquire = deadline - time.monotonic()
        if remaining_acquire <= 0.0:
            with self._lock:
                self._total_timed_out += 1
            raise InferenceTimeoutAPIError(timeout_sec)

        try:
            await asyncio.wait_for(sem.acquire(), timeout=remaining_acquire)
        except asyncio.TimeoutError as exc:
            with self._lock:
                self._total_timed_out += 1
            raise InferenceTimeoutAPIError(timeout_sec) from exc
        except asyncio.CancelledError:
            with self._lock:
                self._total_cancelled += 1
            raise

        # 2. Permit acquired: check shutdown & submit worker safely under lock
        worker_id = uuid.uuid4().hex
        waiter: asyncio.Future[T] = loop.create_future()

        with self._lock:
            if self._shutting_down:
                sem.release()
                raise ServiceShuttingDownError()
            try:
                cf_future: concurrent.futures.Future[T] = self._executor.submit(
                    fn, *args, **kwargs
                )
            except Exception:
                sem.release()
                raise
            self._total_submitted += 1
            self._active_workers[worker_id] = _ActiveWorkerEntry(
                worker_id=worker_id,
                inspection_id=inspection_id,
                future=cf_future,
                submitted_at=time.monotonic(),
            )
            current_active = len(self._active_workers)
            if current_active > self._peak_active:
                self._peak_active = current_active

        def _deliver_to_waiter(done_fut: concurrent.futures.Future[T]) -> None:
            if waiter.done():
                return
            exc = done_fut.exception()
            if exc is not None:
                waiter.set_exception(exc)
            else:
                waiter.set_result(done_fut.result())

        def _on_worker_done(done_fut: concurrent.futures.Future[T]) -> None:
            # Observe exception on abandoned workers so Python never warns about unretrieved exceptions
            worker_exc: Optional[BaseException] = None
            try:
                worker_exc = done_fut.exception()
            except BaseException as exc:  # pragma: no cover - defensive
                worker_exc = exc

            should_release = False
            with self._lock:
                entry = self._active_workers.get(worker_id)
                if entry is not None and not entry.done_handled:
                    entry.done_handled = True
                    should_release = True
                    self._active_workers.pop(worker_id, None)
                    if worker_exc is not None:
                        self._total_failed += 1
                    else:
                        self._total_completed += 1
                    self._idle_condition.notify_all()

            if should_release and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(sem.release)
                    loop.call_soon_threadsafe(_deliver_to_waiter, done_fut)
                except RuntimeError:
                    # Event loop closed during hard teardown; nothing safely deliverable
                    pass

        cf_future.add_done_callback(_on_worker_done)

        # 3. Wait up to remaining deadline on decoupled asyncio waiter (never cancels cf_future)
        remaining_wait = deadline - time.monotonic()
        if remaining_wait <= 0.0:
            if not waiter.done():
                waiter.cancel()
            with self._lock:
                self._total_timed_out += 1
            raise InferenceTimeoutAPIError(timeout_sec)

        try:
            return await asyncio.wait_for(waiter, timeout=remaining_wait)
        except asyncio.TimeoutError as exc:
            with self._lock:
                self._total_timed_out += 1
            logger.warning(
                "Inference timed out after %.2fs for inspection=%s; worker=%s remains active until thread finishes.",
                timeout_sec,
                inspection_id,
                worker_id[:8],
            )
            raise InferenceTimeoutAPIError(timeout_sec) from exc
        except asyncio.CancelledError:
            with self._lock:
                self._total_cancelled += 1
            logger.info(
                "Request cancelled for inspection=%s; worker=%s remains tracked until thread completion.",
                inspection_id,
                worker_id[:8],
            )
            raise

    async def shutdown(self, *, grace_period_sec: float = 30.0) -> bool:
        """Stops accepting submissions and waits up to grace_period_sec for active workers.

        Returns True if all active workers drained before shutting down the executor;
        returns False if one or more native worker threads exceeded `grace_period_sec`.
        Never cancels or lies about terminating running native threads.
        """
        with self._lock:
            self._shutting_down = True
            active_now = len(self._active_workers)

        if active_now > 0:
            logger.info(
                "WorkerManager shutdown initiated with %d active worker(s); waiting up to %.2fs.",
                active_now,
                grace_period_sec,
            )

        def _wait_for_drain() -> bool:
            end_time = time.monotonic() + float(grace_period_sec)
            with self._lock:
                while self._active_workers:
                    remaining = end_time - time.monotonic()
                    if remaining <= 0.0:
                        return False
                    self._idle_condition.wait(timeout=remaining)
                return True

        drained = await asyncio.to_thread(_wait_for_drain)
        if drained:
            self._executor.shutdown(wait=True, cancel_futures=False)
            logger.info("WorkerManager drained all active workers cleanly.")
        else:
            remaining_count = self.active_count
            self._executor.shutdown(wait=False, cancel_futures=False)
            logger.warning(
                "WorkerManager grace period (%.2fs) expired with %d active native worker(s) still running.",
                grace_period_sec,
                remaining_count,
            )
        return drained
