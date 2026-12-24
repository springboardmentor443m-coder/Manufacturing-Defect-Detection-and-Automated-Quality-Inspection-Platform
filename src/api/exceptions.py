"""VisionInspect AI — Centralized API Exceptions and Error Handlers."""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from src.api.middleware import get_request_id
from src.api.schemas.error import ErrorResponse
from src.database.exceptions import (
    DatabaseDriverUnavailableError,
    DatabaseError,
    DatabaseNotConfiguredError,
    EntityNotFoundError,
    InvalidPaginationError,
)
from src.inference.base import (
    ArtifactVerificationError,
    InferenceError,
    InvalidImageInputError,
    InvalidOutputShapeError,
    ModelExecutionError,
    ModelInitializationError,
    NonFiniteOutputError,
    PreprocessingFailedError,
    UnsupportedCategoryError,
    UnsupportedModelTypeError,
)
from src.inference.registry import (
    ArtifactIntegrityError as RegistryArtifactIntegrityError,
    ArtifactNotFoundError as RegistryArtifactNotFoundError,
    ProtocolConfigurationError,
    RegistryError,
    UnknownCategoryError,
)
from src.postprocessing.geometry import PostProcessingError
from src.quality.exceptions import QualityControlError
from src.storage.exceptions import (
    ArtifactNotFoundError as StorageArtifactNotFoundError,
    InvalidStorageKeyError,
    StorageError,
    StorageIntegrityError,
    StorageValidationError,
)

logger = logging.getLogger("visioninspect.api.errors")


class APIServiceError(Exception):
    """Base HTTP-mapped service exception carrying safe client-facing metadata."""

    def __init__(
        self,
        *,
        status_code: int,
        error_code: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.error_code = str(error_code)
        self.message = str(message)
        self.details = details
        self.headers = headers


class PayloadTooLargeAPIError(APIServiceError):
    def __init__(self, max_mb: int) -> None:
        super().__init__(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            error_code="ERR_PAYLOAD_TOO_LARGE",
            message=f"Uploaded file exceeds maximum allowed size of {max_mb} MB.",
            details={"max_upload_size_mb": max_mb},
        )


class InvalidUploadAPIError(APIServiceError):
    def __init__(
        self,
        *,
        status_code: int = status.HTTP_422_UNPROCESSABLE_ENTITY,
        error_code: str = "ERR_INVALID_UPLOAD",
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(
            status_code=status_code,
            error_code=error_code,
            message=message,
            details=details,
        )


class InferenceTimeoutAPIError(APIServiceError):
    def __init__(self, timeout_sec: float) -> None:
        super().__init__(
            status_code=status.HTTP_504_GATEWAY_TIMEOUT,
            error_code="ERR_INFERENCE_TIMEOUT",
            message=f"Inspection inference exceeded configured timeout ({timeout_sec:.2f}s).",
            details={"timeout_sec": timeout_sec},
        )


def _error_json(
    request: Request,
    *,
    status_code: int,
    error_code: str,
    message: str,
    details: Optional[Dict[str, Any]] = None,
) -> JSONResponse:
    req_id = getattr(request.state, "request_id", None) or get_request_id()
    body = ErrorResponse(
        error_code=error_code,
        message=message,
        request_id=req_id,
        details=details,
    )
    resp = JSONResponse(
        status_code=status_code,
        content=body.model_dump(mode="json"),
    )
    if req_id:
        resp.headers["X-Request-ID"] = req_id
    return resp


def register_exception_handlers(app: FastAPI) -> None:
    """Attaches centralized structured JSON exception handlers to the FastAPI app."""

    @app.exception_handler(APIServiceError)
    async def _handle_api_error(request: Request, exc: APIServiceError) -> JSONResponse:
        logger.warning(
            "API error %s (%d): %s", exc.error_code, exc.status_code, exc.message
        )
        resp = _error_json(
            request,
            status_code=exc.status_code,
            error_code=exc.error_code,
            message=exc.message,
            details=exc.details,
        )
        if exc.headers:
            for k, v in exc.headers.items():
                resp.headers[k] = v
        return resp

    @app.exception_handler(RequestValidationError)
    async def _handle_request_validation(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        safe_errors = [
            {
                "loc": list(err.get("loc", ())),
                "msg": str(err.get("msg", "Invalid field")),
                "type": str(err.get("type", "validation_error")),
            }
            for err in exc.errors()
        ]
        return _error_json(
            request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error_code="ERR_REQUEST_VALIDATION_FAILED",
            message="Request parameter validation failed.",
            details={"errors": safe_errors},
        )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exc(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return _error_json(
            request,
            status_code=exc.status_code,
            error_code=f"ERR_HTTP_{exc.status_code}",
            message=str(exc.detail) if exc.detail else "HTTP request error.",
        )

    @app.exception_handler(UnknownCategoryError)
    @app.exception_handler(UnsupportedCategoryError)
    async def _handle_bad_category(request: Request, exc: Exception) -> JSONResponse:
        return _error_json(
            request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error_code="ERR_UNSUPPORTED_CATEGORY",
            message=str(exc),
        )

    @app.exception_handler(UnsupportedModelTypeError)
    async def _handle_bad_model_mode(
        request: Request, exc: UnsupportedModelTypeError
    ) -> JSONResponse:
        return _error_json(
            request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error_code="ERR_UNSUPPORTED_MODEL_MODE",
            message=str(exc),
        )

    @app.exception_handler(InvalidImageInputError)
    @app.exception_handler(PreprocessingFailedError)
    async def _handle_bad_image(request: Request, exc: Exception) -> JSONResponse:
        return _error_json(
            request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error_code="ERR_CORRUPT_IMAGE",
            message="Uploaded image could not be decoded or validated.",
        )

    @app.exception_handler(EntityNotFoundError)
    async def _handle_missing_inspection(
        request: Request, exc: EntityNotFoundError
    ) -> JSONResponse:
        return _error_json(
            request,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="ERR_INSPECTION_NOT_FOUND",
            message="Requested inspection was not found.",
        )

    @app.exception_handler(StorageArtifactNotFoundError)
    async def _handle_missing_artifact(
        request: Request, exc: StorageArtifactNotFoundError
    ) -> JSONResponse:
        return _error_json(
            request,
            status_code=status.HTTP_404_NOT_FOUND,
            error_code="ERR_ARTIFACT_NOT_FOUND",
            message="Requested inspection artifact was not found.",
        )

    @app.exception_handler(InvalidStorageKeyError)
    async def _handle_bad_storage_key(
        request: Request, exc: InvalidStorageKeyError
    ) -> JSONResponse:
        return _error_json(
            request,
            status_code=status.HTTP_400_BAD_REQUEST,
            error_code="ERR_INVALID_STORAGE_KEY",
            message="Invalid artifact storage reference.",
        )

    @app.exception_handler(ArtifactVerificationError)
    @app.exception_handler(RegistryArtifactIntegrityError)
    @app.exception_handler(RegistryArtifactNotFoundError)
    @app.exception_handler(ProtocolConfigurationError)
    @app.exception_handler(RegistryError)
    @app.exception_handler(ModelInitializationError)
    async def _handle_model_unavailable(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error("Model integrity/initialization error: %s", type(exc).__name__)
        return _error_json(
            request,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="ERR_MODEL_UNAVAILABLE",
            message="Requested model artifacts are unavailable or failed verification.",
        )

    @app.exception_handler(ModelExecutionError)
    @app.exception_handler(InvalidOutputShapeError)
    @app.exception_handler(NonFiniteOutputError)
    @app.exception_handler(InferenceError)
    async def _handle_inference_exec_error(
        request: Request, exc: InferenceError
    ) -> JSONResponse:
        logger.error("Inference execution error: %s", type(exc).__name__)
        return _error_json(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ERR_INFERENCE_FAILED",
            message="Model inference execution failed.",
        )

    @app.exception_handler(PostProcessingError)
    async def _handle_postprocessing_error(
        request: Request, exc: PostProcessingError
    ) -> JSONResponse:
        logger.error("Post-processing error: %s", type(exc).__name__)
        return _error_json(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ERR_POSTPROCESSING_FAILED",
            message="Visual post-processing failed.",
        )

    @app.exception_handler(QualityControlError)
    async def _handle_qc_error(
        request: Request, exc: QualityControlError
    ) -> JSONResponse:
        logger.error("QC evaluation error: %s", type(exc).__name__)
        return _error_json(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ERR_QC_EVALUATION_FAILED",
            message="Quality control evaluation failed.",
        )

    @app.exception_handler(DatabaseNotConfiguredError)
    @app.exception_handler(DatabaseDriverUnavailableError)
    async def _handle_db_unavailable(
        request: Request, exc: Exception
    ) -> JSONResponse:
        logger.error("Database unavailable: %s", type(exc).__name__)
        return _error_json(
            request,
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            error_code="ERR_DATABASE_UNAVAILABLE",
            message="Database service is unavailable or not configured.",
        )

    @app.exception_handler(InvalidPaginationError)
    async def _handle_bad_pagination(
        request: Request, exc: InvalidPaginationError
    ) -> JSONResponse:
        return _error_json(
            request,
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            error_code="ERR_INVALID_PAGINATION",
            message=str(exc),
        )

    @app.exception_handler(DatabaseError)
    async def _handle_db_error(request: Request, exc: DatabaseError) -> JSONResponse:
        logger.error("Database operation failure: %s", type(exc).__name__)
        return _error_json(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ERR_DATABASE_ERROR",
            message="Persistence operation failed.",
        )

    @app.exception_handler(StorageIntegrityError)
    @app.exception_handler(StorageValidationError)
    @app.exception_handler(StorageError)
    async def _handle_storage_error(
        request: Request, exc: StorageError
    ) -> JSONResponse:
        logger.error("Artifact storage failure: %s", type(exc).__name__)
        return _error_json(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ERR_STORAGE_FAILED",
            message="Artifact storage operation failed.",
        )

    @app.exception_handler(Exception)
    async def _handle_unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled internal error: %s", type(exc).__name__)
        return _error_json(
            request,
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            error_code="ERR_INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
        )
