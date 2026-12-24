"""VisionInspect AI — Inspection & Artifact Retrieval HTTP Routes."""

from __future__ import annotations

import uuid
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, Query, Response, UploadFile, status

from src.api.dependencies import (
    get_artifact_service,
    get_inspection_service,
    require_authenticated_user,
    require_authenticated_user_with_csrf,
)
from src.api.schemas.inspection import InspectionResponse
from src.api.services import ArtifactRetrievalService, AuthenticatedContext, InspectionApplicationService
from src.storage import ArtifactType

router = APIRouter(prefix="/inspections", tags=["Inspections"])


@router.post(
    "",
    response_model=InspectionResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Run synchronous visual quality inspection on an uploaded image",
)
async def create_inspection(
    image: Optional[UploadFile] = File(default=None),
    category: str = Form(...),
    model_mode: str = Form(default="dual"),
    _auth: AuthenticatedContext = Depends(require_authenticated_user_with_csrf),
    service: InspectionApplicationService = Depends(get_inspection_service),
) -> InspectionResponse:
    return await service.create_inspection(
        image_file=image,
        category=category,
        model_mode=model_mode,
    )


@router.get(
    "/{inspection_id}",
    response_model=InspectionResponse,
    summary="Retrieve persisted inspection result, model executions, QC decision, and artifact links",
)
async def get_inspection(
    inspection_id: uuid.UUID,
    _auth: AuthenticatedContext = Depends(require_authenticated_user),
    service: InspectionApplicationService = Depends(get_inspection_service),
) -> InspectionResponse:
    return await service.get_inspection(inspection_id)


@router.get(
    "/{inspection_id}/overlay",
    summary="Retrieve stored visual inspection artifact PNG/image bytes",
)
async def get_inspection_overlay(
    inspection_id: uuid.UUID,
    artifact_type: Optional[ArtifactType] = Query(default=None),
    _auth: AuthenticatedContext = Depends(require_authenticated_user),
    service: ArtifactRetrievalService = Depends(get_artifact_service),
) -> Response:
    content, content_type, sha256, resolved_type = await service.get_inspection_artifact(
        inspection_id=inspection_id,
        artifact_type=artifact_type,
    )
    return Response(
        content=content,
        media_type=content_type,
        headers={
            "X-Artifact-SHA256": sha256,
            "X-Artifact-Type": resolved_type,
            "Cache-Control": "no-store",
        },
    )
