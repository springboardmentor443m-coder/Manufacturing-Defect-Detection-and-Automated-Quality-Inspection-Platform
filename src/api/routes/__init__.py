"""VisionInspect AI — FastAPI Routers Package."""

from .analytics import router as analytics_router
from .auth import router as auth_router
from .health import router as health_router
from .inspections import router as inspections_router
from .models import router as models_router

__all__ = [
    "analytics_router",
    "auth_router",
    "health_router",
    "inspections_router",
    "models_router",
]
