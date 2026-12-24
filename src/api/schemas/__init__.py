"""VisionInspect AI — FastAPI Schemas Package."""

from .analytics import AnalyticsFilterSchema, AnalyticsOverviewResponse
from .auth import (
    AuthSessionResponse,
    ForgotPasswordRequest,
    LoginRequest,
    LogoutResponse,
    RegisterRequest,
    ResetPasswordRequest,
    UserProfileSchema,
)
from .error import ErrorResponse
from .inspection import (
    ArtifactLinkSchema,
    InspectionResponse,
    ModelExecutionSummarySchema,
    QCDecisionSummarySchema,
)
from .models import CategoryModelsSchema, ModelArtifactStatusSchema, ModelsCatalogResponse

__all__ = [
    "AnalyticsFilterSchema",
    "AnalyticsOverviewResponse",
    "ArtifactLinkSchema",
    "AuthSessionResponse",
    "CategoryModelsSchema",
    "ErrorResponse",
    "ForgotPasswordRequest",
    "InspectionResponse",
    "LoginRequest",
    "LogoutResponse",
    "ModelArtifactStatusSchema",
    "ModelExecutionSummarySchema",
    "ModelsCatalogResponse",
    "QCDecisionSummarySchema",
    "RegisterRequest",
    "ResetPasswordRequest",
    "UserProfileSchema",
]
