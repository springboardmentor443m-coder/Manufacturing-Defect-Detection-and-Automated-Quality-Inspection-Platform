"""FastAPI entrypoint for VisionInspect AI."""

from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.routes import analytics, auth, inspections, models
from app.api.routes import settings as settings_routes
from app.core.config import settings
from app.database.database import get_db, init_db
from app.schemas.inspection import HealthResponse


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.ensure_directories()
    init_db()
    yield


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description=(
        "Academic research prototype for manufacturing defect detection and "
        "automated quality inspection based on the MVTec AD dataset. "
        "Not a validated safety-critical industrial inspection system."
    ),
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(inspections.router)
app.include_router(analytics.router)
app.include_router(models.router)
app.include_router(settings_routes.router)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health_check(db: Session = Depends(get_db)) -> HealthResponse:
    """Verify API and database connectivity."""
    db.execute(text("SELECT 1"))
    return HealthResponse(
        status="ok",
        app_name=settings.APP_NAME,
        version=settings.APP_VERSION,
        database="connected",
        environment=settings.ENVIRONMENT,
    )
