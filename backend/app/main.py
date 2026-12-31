from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import threading
from app.core.config import settings
from app.db.database import Base,engine
from app.api import auth,inspections,analytics,reports,models,users
from app.services.inference import warmup
app=FastAPI(title=settings.app_name,version='1.0.0',description='Manufacturing image inspection and quality analytics API')
# Accept the configured origins plus local/LAN dev origins on any port so the dashboard
# and model pages work from localhost, 127.0.0.1 and network addresses alike.
_configured_origins=[x.strip() for x in settings.frontend_origins.split(',') if x.strip()]
_dev_origin_regex=r'https?://(localhost|127\.0\.0\.1|10\.\d{1,3}\.\d{1,3}\.\d{1,3}|192\.168\.\d{1,3}\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3})(:\d+)?'
app.add_middleware(CORSMiddleware,allow_origins=_configured_origins,allow_origin_regex=_dev_origin_regex,allow_credentials=True,allow_methods=['*'],allow_headers=['*'])
@app.on_event('startup')
def startup():
 Base.metadata.create_all(bind=engine); Path(settings.upload_dir).mkdir(parents=True,exist_ok=True); Path(settings.artifact_dir).mkdir(parents=True,exist_ok=True)
 if settings.warmup_models: threading.Thread(target=warmup,daemon=True).start()
 # Best-effort PDF dependency pre-import; reportlab stays optional (503 only on report requests if missing).
 threading.Thread(target=reports.warmup_reportlab,daemon=True).start()
@app.get('/api/health')
def health(): return {'status':'ok','service':'VisionInspect AI'}
app.include_router(auth.router,prefix='/api'); app.include_router(inspections.router,prefix='/api'); app.include_router(analytics.router,prefix='/api'); app.include_router(reports.router,prefix='/api'); app.include_router(models.router,prefix='/api'); app.include_router(users.router,prefix='/api')
