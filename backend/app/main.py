import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import select, text

from app.core.config import get_settings
from app.core.security import hash_password
from app.db import Base, SessionLocal, add_missing_columns, engine
from app.models import Role, User
from app.routers import auth, batches, dashboard, dataset, detection, processing, quality, users

settings = get_settings()
log = logging.getLogger("visioninspect")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

VERSION = "1.0.0"


def init_db() -> None:
    Base.metadata.create_all(bind=engine)
    add_missing_columns()
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    with SessionLocal() as db:
        # Rename the original local demo account while keeping its permissions
        # so the complete upload/inspection demo remains available.
        if settings.environment == "development":
            old = db.scalar(select(User).where(User.email == "admin@visioninspect.ai"))
            new = db.scalar(select(User).where(User.email == settings.first_admin_email.lower()))
            if old is not None and new is None:
                old.email = settings.first_admin_email.lower()
                old.full_name = "User One"
                old.hashed_password = hash_password(settings.first_admin_password)
                db.commit()
        if db.scalar(select(User.id).limit(1)) is None:
            db.add(
                User(
                    email=settings.first_admin_email.lower(),
                    full_name="User One",
                    role=Role.admin,
                    hashed_password=hash_password(settings.first_admin_password),
                )
            )
            db.commit()


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings.check_production_safety()
    init_db()
    log.info("VisionInspect AI %s started (env=%s, db=%s)", VERSION, settings.environment, engine.dialect.name)
    yield


app = FastAPI(title=settings.app_name, version=VERSION, lifespan=lifespan,
              description="AI-powered manufacturing defect detection and quality inspection platform.")
app.add_middleware(GZipMiddleware, minimum_size=1024)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def timing(request: Request, call_next):
    """Adds X-Response-Time and logs slow requests (response-time metric from the brief)."""
    t0 = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:  # never leak a stack trace to clients
        log.exception("unhandled error on %s %s", request.method, request.url.path)
        return JSONResponse({"detail": "Internal server error"}, status_code=500)
    ms = (time.perf_counter() - t0) * 1000
    response.headers["X-Response-Time"] = f"{ms:.1f}ms"
    if ms > settings.slow_request_ms:
        log.warning("slow request %s %s took %.0f ms", request.method, request.url.path, ms)
    return response


for r in (auth.router, users.router, batches.router, dataset.router, dashboard.router, detection.router, processing.router, quality.router):
    app.include_router(r, prefix=settings.api_prefix)


@app.get("/api/health", tags=["health"])
def health():
    """Liveness: the process is up."""
    return {"status": "ok", "app": settings.app_name, "version": VERSION}


@app.get("/api/health/ready", tags=["health"])
def ready():
    """Readiness: database reachable, storage writable, models available."""
    from app.ml import service as ml
    from app.services import mvtec

    checks = {}
    try:
        with engine.connect() as c:
            c.execute(text("SELECT 1"))
        checks["database"] = "ok"
    except Exception as e:  # pragma: no cover - depends on infrastructure
        checks["database"] = f"error: {type(e).__name__}"
    try:
        probe = settings.storage_dir / ".write_probe"
        probe.write_text("ok")
        probe.unlink()
        checks["storage"] = "ok"
    except Exception as e:  # pragma: no cover
        checks["storage"] = f"error: {type(e).__name__}"
    cats = mvtec.list_categories()
    checks["dataset_categories"] = len(cats)
    checks["detectors"] = sum(ml.has_model(c) for c in cats)
    checks["classifiers"] = sum(ml.has_classifier(c) for c in cats)
    ok = checks["database"] == "ok" and checks["storage"] == "ok"
    return JSONResponse({"status": "ready" if ok else "degraded", "version": VERSION, "checks": checks},
                        status_code=200 if ok else 503)
