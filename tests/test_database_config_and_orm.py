"""Focused tests for Phase 5D DB settings, engine lifecycle, SQLAlchemy ORM, and Alembic structure."""

from __future__ import annotations

import ast
import configparser
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from pydantic import ValidationError
from sqlalchemy.dialects import postgresql
from sqlalchemy.schema import CreateTable

from src.core.config import Settings
from src.database import (
    ArtifactMetadataORM,
    Base,
    DatabaseDriverUnavailableError,
    DatabaseManager,
    DatabaseNotConfiguredError,
    InspectionORM,
    ModelExecutionORM,
    QCDecisionORM,
)
from src.quality import (
    InspectionEvidence,
    PatchCoreEvidence,
    QCDecisionEngine,
    QCDisposition,
    load_qc_policy,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_database_settings_validation_and_lazy_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    s_none = Settings()
    assert s_none.DATABASE_URL is None
    assert s_none.DB_POOL_SIZE == 5

    # Missing URL allows Settings & DatabaseManager construction without error,
    # failing cleanly ONLY when DB initialization is requested.
    mgr_none = DatabaseManager(s_none)
    assert mgr_none.is_initialized is False
    with pytest.raises(DatabaseNotConfiguredError):
        mgr_none.initialize()

    # Unsupported URL schemes rejected clearly without leaking credentials
    for bad_url in (
        "sqlite:///local.db",
        "mysql+aiomysql://u:secret99@localhost/db",
        "postgresql://u:secret99@localhost/db",
        "   ",
    ):
        with pytest.raises(ValidationError) as exc_info:
            Settings(DATABASE_URL=bad_url)
        assert "secret99" not in str(exc_info.value)

    # Valid postgresql+asyncpg URL & pool configuration validated
    s_pg = Settings(
        DATABASE_URL="postgresql+asyncpg://operator:pg_secret_pw@db:5432/visioninspect",
        DB_POOL_SIZE=8,
        DB_MAX_OVERFLOW=4,
    )
    assert "pg_secret_pw" not in repr(s_pg)
    assert s_pg.safe_model_dump()["DATABASE_URL"] == "***"

    # Without asyncpg installed locally, initialize() raises DatabaseDriverUnavailableError cleanly
    mgr_pg = DatabaseManager(s_pg)
    try:
        import asyncpg  # noqa: F401
        has_asyncpg = True
    except ImportError:
        has_asyncpg = False

    if not has_asyncpg:
        with pytest.raises(DatabaseDriverUnavailableError) as drv_exc:
            mgr_pg.initialize()
        assert "pg_secret_pw" not in str(drv_exc.value)


def test_orm_schema_postgresql_ddl_indexes_and_phase5c_compatibility() -> None:
    expected_tables = {
        "inspections",
        "model_executions",
        "qc_decisions",
        "artifact_metadata",
        "users",
        "user_sessions",
    }
    assert set(Base.metadata.tables.keys()) == expected_tables

    # Verify PostgreSQL dialect DDL compiles cleanly for all tables (UUID & JSONB)
    pg_dialect = postgresql.dialect()
    for name, table in Base.metadata.tables.items():
        ddl = str(CreateTable(table).compile(dialect=pg_dialect))
        assert f"CREATE TABLE {name}" in ddl

    # Composite history index exists
    insp_indexes = {idx.name for idx in Base.metadata.tables["inspections"].indexes}
    assert "ix_inspections_category_status_created" in insp_indexes

    # Auth FK cascades cleanly when a user is deleted
    user_session_fks = list(Base.metadata.tables["user_sessions"].foreign_keys)
    assert len(user_session_fks) == 1
    assert user_session_fks[0].target_fullname == "users.id"
    assert user_session_fks[0].ondelete == "CASCADE"

    # Foreign keys use CASCADE on child tables
    for child in ("model_executions", "qc_decisions", "artifact_metadata"):
        fks = list(Base.metadata.tables[child].foreign_keys)
        assert len(fks) == 1
        assert fks[0].target_fullname == "inspections.id"
        assert fks[0].ondelete == "CASCADE"

    # Nullable fields support incomplete/failed inspection before completion
    incomplete = InspectionORM(
        category="bottle",
        execution_mode="dual",
        lifecycle_status="PENDING",
    )
    assert incomplete.completed_at is None
    assert incomplete.image_width is None

    # Phase 5C QCDecisionResult translates without mutating original decision
    ev = InspectionEvidence(
        category="bottle",
        input_width=256,
        input_height=256,
        processed_width=256,
        processed_height=256,
        patchcore=PatchCoreEvidence(
            category="bottle",
            available=True,
            anomaly_score=3.1,
            calibrated_threshold=3.9,
            is_anomaly=False,
            protocol="protocol_b",
        ),
    )
    pol = load_qc_policy("bottle", policy_dir=REPO_ROOT / "configs" / "quality")
    qc_res = QCDecisionEngine().evaluate(ev, pol, timestamp_utc="2026-12-05T07:10:00+00:00")
    snap = qc_res.model_dump()

    orm_dec = QCDecisionORM.from_qc_result(inspection_id=uuid.uuid4(), result=qc_res)
    assert orm_dec.disposition == QCDisposition.UNDECIDED.value
    assert orm_dec.operational_status == qc_res.operational_status.value
    assert "QC_POLICY_UNCONFIGURED" in orm_dec.reason_codes
    assert qc_res.model_dump() == snap


def test_alembic_files_and_no_import_side_effects() -> None:
    alembic_ini = REPO_ROOT / "alembic.ini"
    alembic_env = REPO_ROOT / "alembic" / "env.py"
    initial_rev = REPO_ROOT / "alembic" / "versions" / "001_initial_schema.py"
    assert alembic_ini.is_file() and alembic_env.is_file() and initial_rev.is_file()

    cp = configparser.ConfigParser()
    cp.read(alembic_ini, encoding="utf-8")
    assert cp.get("alembic", "script_location") == "alembic"
    assert not cp.has_option("alembic", "sqlalchemy.url")

    # AST compile check for env.py & migration
    for py_path in (alembic_env, initial_rev):
        ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))

    # Migration defines upgrade/downgrade for all 4 ORM tables
    rev_text = initial_rev.read_text(encoding="utf-8")
    for tbl in ("inspections", "model_executions", "qc_decisions", "artifact_metadata"):
        assert f'"{tbl}"' in rev_text

    # Subprocess check: importing src.database and src.storage does NOT import torch or connect DB
    code = (
        "import sys; "
        "import src.database; "
        "import src.storage; "
        "assert 'torch' not in sys.modules, 'src.database/storage must not import torch'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
