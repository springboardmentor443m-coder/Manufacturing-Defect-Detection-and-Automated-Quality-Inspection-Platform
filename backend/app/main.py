import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import settings
from app.core.database import Base, engine
from app.api import auth, images, inspections, dashboard

# Import models so tables are registered
from app.models import user as _user, inspection as _inspection  # noqa: F401

Base.metadata.create_all(bind=engine)
os.makedirs(settings.upload_dir, exist_ok=True)

app = FastAPI(title=settings.app_name)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(auth.router)
app.include_router(images.router)
app.include_router(inspections.router)
app.include_router(dashboard.router)


@app.get("/")
def root():
    return {"name": settings.app_name, "status": "ok", "milestone": 1}
