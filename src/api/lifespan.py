"""VisionInspect AI — FastAPI Application Lifespan and Resource Container."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from fastapi import FastAPI

from src.api.auth_security import AuthRateLimiter
from src.api.middleware import configure_api_logging
from src.api.worker_manager import InFlightRequestTracker, InferenceWorkerManager
from src.core.config import Settings, get_settings
from src.database.exceptions import DatabaseNotConfiguredError
from src.database.session import DatabaseManager
from src.inference.dispatcher import InferenceDispatcher
from src.inference.registry import ModelRegistry, RegistryError, VerificationResult
from src.postprocessing import DefectPostProcessor, InspectionVisualizer
from src.quality import QCDecisionEngine
from src.storage import ArtifactStore, LocalFileArtifactStore

logger = logging.getLogger("visioninspect.api.lifespan")


@dataclass
class AppContainer:
    """Explicit runtime dependency container stored on `app.state.container`."""

    settings: Settings
    registry: ModelRegistry
    dispatcher: InferenceDispatcher
    postprocessor: DefectPostProcessor
    visualizer: InspectionVisualizer
    qc_engine: QCDecisionEngine
    artifact_store: ArtifactStore
    db_manager: Optional[DatabaseManager]
    session_factory: Optional[Callable[[], Any]]
    worker_manager: InferenceWorkerManager
    request_tracker: InFlightRequestTracker
    rate_limiter: AuthRateLimiter = field(default_factory=AuthRateLimiter)
    require_database: bool = False
    is_ready: bool = False
    verification_results: Dict[str, VerificationResult] = field(default_factory=dict)
    startup_errors: List[str] = field(default_factory=list)


def build_lifespan(
    *,
    settings: Optional[Settings] = None,
    session_factory_override: Optional[Callable[[], Any]] = None,
    registry_override: Optional[ModelRegistry] = None,
    dispatcher_override: Optional[InferenceDispatcher] = None,
    artifact_store_override: Optional[ArtifactStore] = None,
    verify_registry_on_startup: bool = True,
    strict_startup: Optional[bool] = None,
    require_database: Optional[bool] = None,
    warmup_on_startup: bool = False,
):
    """Creates an async FastAPI lifespan context manager with explicit resource lifecycle."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        cfg = settings if settings is not None else get_settings()
        configure_api_logging(cfg.LOG_LEVEL)

        strict = (
            bool(strict_startup)
            if strict_startup is not None
            else (cfg.APP_ENV == "production")
        )
        require_db = (
            bool(require_database)
            if require_database is not None
            else (cfg.APP_ENV == "production")
        )

        registry = registry_override or ModelRegistry.from_settings(cfg)
        verification_results: Dict[str, VerificationResult] = {}
        startup_errors: List[str] = []

        if verify_registry_on_startup:
            for cat in registry.list_categories():
                try:
                    verification_results[cat] = registry.verify_category(cat)
                except RegistryError as exc:
                    msg = f"{cat}: {type(exc).__name__}"
                    startup_errors.append(msg)
                    logger.error("Startup verification failed for %s: %s", cat, exc)
                    if strict:
                        raise

        dispatcher = dispatcher_override or InferenceDispatcher(
            registry=registry,
            device=cfg.ML_DEVICE,
        )
        if warmup_on_startup:
            dispatcher.warmup()

        postprocessor = DefectPostProcessor()
        visualizer = InspectionVisualizer()
        qc_engine = QCDecisionEngine()
        artifact_store = artifact_store_override or LocalFileArtifactStore.from_settings(cfg)

        db_manager: Optional[DatabaseManager] = None
        session_factory: Optional[Callable[[], Any]] = session_factory_override
        worker_manager: Optional[InferenceWorkerManager] = None
        try:
            if session_factory is None:
                if cfg.DATABASE_URL is not None:
                    db_manager = DatabaseManager(cfg)
                    db_manager.initialize()
                    session_factory = db_manager.session_factory
                elif require_db:
                    raise DatabaseNotConfiguredError(
                        "DATABASE_URL is mandatory when require_database=True."
                    )

            worker_manager = InferenceWorkerManager(
                max_workers=cfg.MAX_CONCURRENT_INFERENCES
            )
            request_tracker = InFlightRequestTracker()
        except Exception:
            if worker_manager is not None:
                try:
                    await worker_manager.shutdown(grace_period_sec=1.0)
                except Exception:
                    pass
            if db_manager is not None:
                try:
                    await db_manager.dispose()
                except Exception:
                    pass
            raise

        container = AppContainer(
            settings=cfg,
            registry=registry,
            dispatcher=dispatcher,
            postprocessor=postprocessor,
            visualizer=visualizer,
            qc_engine=qc_engine,
            artifact_store=artifact_store,
            db_manager=db_manager,
            session_factory=session_factory,
            worker_manager=worker_manager,
            request_tracker=request_tracker,
            rate_limiter=AuthRateLimiter(),
            require_database=require_db,
            is_ready=True,
            verification_results=verification_results,
            startup_errors=startup_errors,
        )
        app.state.container = container
        logger.info(
            "VisionInspect AI API started (env=%s, protocol=%s, db_configured=%s, verified_categories=%d)",
            cfg.APP_ENV,
            registry.active_protocol,
            session_factory is not None,
            len(verification_results),
        )

        try:
            yield
        finally:
            container.is_ready = False
            drained = True
            try:
                drained = await container.worker_manager.shutdown(
                    grace_period_sec=cfg.SHUTDOWN_GRACE_PERIOD_SEC
                )
            except Exception as exc:
                drained = False
                logger.exception("Error shutting down InferenceWorkerManager: %s", exc)

            if drained:
                try:
                    container.dispatcher.clear_cache()
                except Exception as exc:
                    logger.exception("Error clearing model dispatcher cache on shutdown: %s", exc)
            else:
                logger.warning(
                    "Skipping dispatcher.clear_cache() because %d active worker(s) did not drain within %.2fs.",
                    container.worker_manager.active_count,
                    cfg.SHUTDOWN_GRACE_PERIOD_SEC,
                )

            req_drained = await container.request_tracker.wait_for_drain(
                grace_period_sec=min(cfg.SHUTDOWN_GRACE_PERIOD_SEC, 10.0)
            )
            if not req_drained:
                logger.warning(
                    "Request drain grace period expired with %d in-flight request(s) before DB disposal.",
                    container.request_tracker.active_count,
                )

            if container.db_manager is not None:
                try:
                    await container.db_manager.dispose()
                except Exception as exc:
                    logger.exception("Error disposing DatabaseManager on shutdown: %s", exc)
            logger.info("VisionInspect AI API shutdown completed.")

    return lifespan
