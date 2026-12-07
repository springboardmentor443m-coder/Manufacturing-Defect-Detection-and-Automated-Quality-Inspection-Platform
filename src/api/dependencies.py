"""VisionInspect AI — FastAPI Request Dependency Providers."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, status

from src.api.lifespan import AppContainer
from src.api.services import (
    AnalyticsService,
    ArtifactRetrievalService,
    InspectionApplicationService,
    ModelsCatalogService,
)


def get_container(request: Request) -> AppContainer:
    """Returns initialized runtime container from `app.state`."""
    container = getattr(request.app.state, "container", None)
    if container is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Application runtime container is not initialized.",
        )
    return container


def get_inspection_service(
    container: AppContainer = Depends(get_container),
) -> InspectionApplicationService:
    return InspectionApplicationService(
        settings=container.settings,
        registry=container.registry,
        dispatcher=container.dispatcher,
        postprocessor=container.postprocessor,
        visualizer=container.visualizer,
        qc_engine=container.qc_engine,
        artifact_store=container.artifact_store,
        session_factory=container.session_factory,
        worker_manager=container.worker_manager,
        request_tracker=container.request_tracker,
    )


def get_artifact_service(
    container: AppContainer = Depends(get_container),
) -> ArtifactRetrievalService:
    return ArtifactRetrievalService(
        artifact_store=container.artifact_store,
        session_factory=container.session_factory,
    )


def get_analytics_service(
    container: AppContainer = Depends(get_container),
) -> AnalyticsService:
    return AnalyticsService(
        registry=container.registry,
        session_factory=container.session_factory,
    )


def get_models_service(
    container: AppContainer = Depends(get_container),
) -> ModelsCatalogService:
    return ModelsCatalogService(registry=container.registry)
