import logging
import socket
from typing import Generator
from urllib.parse import urlparse
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session
from app.core.config import settings
from app.db.base_class import Base

logger = logging.getLogger("uvicorn.error")


def is_postgres_reachable(url: str, timeout: float = 0.8) -> bool:
    """Probe TCP socket and PostgreSQL credentials; fall back cleanly to SQLite if unusable."""
    try:
        parsed = urlparse(url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 5432
        with socket.create_connection((host, port), timeout=timeout):
            pass
        import psycopg
        pg_url = url.replace("postgresql+psycopg://", "postgresql://", 1)
        with psycopg.connect(pg_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        return True
    except Exception:
        return False


# Determine active database URL
active_url = settings.DATABASE_URL
connect_args = {}

if "postgresql" in active_url:
    if not is_postgres_reachable(active_url):
        fallback_url = "sqlite:///./visioninspect.db"
        logger.warning(
            f"⚠️ PostgreSQL on port 5432 is not reachable. Automatically falling back to local SQLite: {fallback_url}"
        )
        active_url = fallback_url
        connect_args["check_same_thread"] = False
elif "sqlite" in active_url:
    connect_args["check_same_thread"] = False

engine = create_engine(
    active_url,
    pool_pre_ping=True,
    connect_args=connect_args,
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)


def init_db_if_needed():
    """Ensure tables and seed users exist if using SQLite fallback."""
    if "sqlite" in active_url:
        import app.models  # noqa: F401 - ensure all models are registered
        from sqlalchemy import inspect as sa_inspect, text
        Base.metadata.create_all(bind=engine)
        # Ensure Phase 5 columns exist on existing SQLite DBs
        insp = sa_inspect(engine)
        if insp.has_table("inspections"):
            cols = {c["name"] for c in insp.get_columns("inspections")}
            with engine.begin() as conn:
                if "ground_truth_label" not in cols:
                    conn.execute(text("ALTER TABLE inspections ADD COLUMN ground_truth_label VARCHAR(50)"))
                if "ground_truth_defect_type" not in cols:
                    conn.execute(text("ALTER TABLE inspections ADD COLUMN ground_truth_defect_type VARCHAR(100)"))
                if "ml_analysis" not in cols:
                    conn.execute(text("ALTER TABLE inspections ADD COLUMN ml_analysis JSON"))
                if "severity_level" not in cols:
                    conn.execute(text("ALTER TABLE inspections ADD COLUMN severity_level VARCHAR(20)"))
                if "severity_mode" not in cols:
                    conn.execute(text("ALTER TABLE inspections ADD COLUMN severity_mode VARCHAR(30)"))
                if "decision_config_version" not in cols:
                    conn.execute(text("ALTER TABLE inspections ADD COLUMN decision_config_version VARCHAR(50)"))
                if "quality_decision" not in cols:
                    conn.execute(text("ALTER TABLE inspections ADD COLUMN quality_decision JSON"))
        if insp.has_table("defects"):
            defect_cols = {c["name"] for c in insp.get_columns("defects")}
            with engine.begin() as conn:
                if "area_px" not in defect_cols:
                    conn.execute(text("ALTER TABLE defects ADD COLUMN area_px INTEGER"))
                if "area_percent" not in defect_cols:
                    conn.execute(text("ALTER TABLE defects ADD COLUMN area_percent FLOAT"))
                if "centroid" not in defect_cols:
                    conn.execute(text("ALTER TABLE defects ADD COLUMN centroid JSON"))
                if "is_border_touching" not in defect_cols:
                    conn.execute(text("ALTER TABLE defects ADD COLUMN is_border_touching BOOLEAN DEFAULT 0"))
                if "severity_mode" not in defect_cols:
                    conn.execute(text("ALTER TABLE defects ADD COLUMN severity_mode VARCHAR(30)"))
                if "severity_level" not in defect_cols:
                    conn.execute(text("ALTER TABLE defects ADD COLUMN severity_level VARCHAR(20)"))
        # Check if users need seeding
        db = SessionLocal()
        try:
            from app.models.user import User
            if db.query(User).count() == 0:
                logger.info("🌱 Seeding default users and products into SQLite...")
                from scripts.seed import seed_database
                seed_database()
        except Exception as e:
            logger.warning(f"Could not auto-seed SQLite: {e}")
        finally:
            db.close()


init_db_if_needed()


def get_db() -> Generator[Session, None, None]:
    """Dependency that provides an active database session and closes it afterwards."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
