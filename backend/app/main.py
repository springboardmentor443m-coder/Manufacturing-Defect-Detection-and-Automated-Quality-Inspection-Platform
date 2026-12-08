from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.core.config import APP_NAME, CORS_ORIGINS
from app.core.database import Base, engine
from app import models
from app.api import health, products, images, dashboard, defects, reports, auth

app = FastAPI(title=APP_NAME, version="0.1.0", description="Manufacturing quality inspection platform API")
app.add_middleware(
    CORSMiddleware, allow_origins=CORS_ORIGINS,
    allow_credentials=True, allow_methods=["*"], allow_headers=["*"]
)

@app.on_event("startup")
def startup():
    Base.metadata.create_all(bind=engine)

@app.get("/")
def root():
    return {"name": APP_NAME, "status": "ok", "milestone": "application foundation"}

app.include_router(health.router)
app.include_router(auth.router)
app.include_router(products.router)
app.include_router(images.router)
app.include_router(dashboard.router)
app.include_router(defects.router)
app.include_router(reports.router)
