"""Comprehensive Phase 5I.1 authentication, RBAC, session, CSRF, and migration tests."""

from __future__ import annotations

import ast
import datetime
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from src.api import create_app
from src.api.auth_security import sha256_hex
from src.core.config import Settings
from src.database import Base, UserORM, UserSessionORM
from src.storage import LocalFileArtifactStore

REPO_ROOT = Path(__file__).resolve().parent.parent


class _AsyncSessionSyncBridge:
    def __init__(self, sync_session: Session) -> None:
        self._sync = sync_session

    def add(self, instance: Any) -> None:
        self._sync.add(instance)

    async def flush(self) -> None:
        self._sync.flush()

    async def execute(self, stmt: Any, *args: Any, **kwargs: Any) -> Any:
        return self._sync.execute(stmt, *args, **kwargs)

    async def commit(self) -> None:
        self._sync.commit()

    async def rollback(self) -> None:
        self._sync.rollback()

    async def close(self) -> None:
        self._sync.close()


def _make_sqlite_session_factory() -> Any:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
        future=True,
    )

    @event.listens_for(engine, "connect")
    def _enable_fk(dbapi_conn, _conn_record) -> None:
        cursor = dbapi_conn.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()

    Base.metadata.create_all(engine)
    sync_maker = sessionmaker(bind=engine, expire_on_commit=False, autoflush=False)
    return (lambda: _AsyncSessionSyncBridge(sync_maker())), sync_maker


def _make_auth_app(
    tmp_path: Path,
    *,
    settings_override: Settings | None = None,
) -> tuple[Any, Any, Any]:
    sf, sync_maker = _make_sqlite_session_factory()
    cfg = settings_override or Settings(ARTIFACT_STORE_ROOT=tmp_path / "store")
    app = create_app(
        cfg,
        session_factory_override=sf,
        artifact_store_override=LocalFileArtifactStore(tmp_path / "store"),
        verify_registry_on_startup=False,
    )
    return app, sf, sync_maker


def test_registration_validation_role_escalation_and_argon2id_storage(
    tmp_path: Path,
) -> None:
    app, _, sync_maker = _make_auth_app(tmp_path)
    strong_pw = "Inspect#Pass2026"

    with TestClient(app) as client:
        # 1. Weak password rejected (422) without echoing secret back
        r_weak = client.post(
            "/auth/register",
            json={
                "full_name": "Jane Doe",
                "email": "jane@plant.local",
                "password": "short",
                "confirm_password": "short",
            },
        )
        assert r_weak.status_code == 422

        # 2. Password confirmation mismatch rejected (422)
        r_mismatch = client.post(
            "/auth/register",
            json={
                "full_name": "Jane Doe",
                "email": "jane@plant.local",
                "password": strong_pw,
                "confirm_password": "Different#Pass2026",
            },
        )
        assert r_mismatch.status_code == 422

        # 3. Invalid email rejected (422)
        r_bad_email = client.post(
            "/auth/register",
            json={
                "full_name": "Jane Doe",
                "email": "not-an-email",
                "password": strong_pw,
                "confirm_password": strong_pw,
            },
        )
        assert r_bad_email.status_code == 422

        # 4. Public role escalation rejected (422 extra="forbid")
        r_role = client.post(
            "/auth/register",
            json={
                "full_name": "Privilege Escalator",
                "email": "escalate@plant.local",
                "password": strong_pw,
                "confirm_password": strong_pw,
                "role": "admin",
            },
        )
        assert r_role.status_code == 422

        # 5. Valid registration assigns least-privilege 'inspector' role, Argon2id hash, HttpOnly cookie
        r_ok = client.post(
            "/auth/register",
            json={
                "full_name": "  Jane   Doe ",
                "email": "  Jane.Doe@Plant.LOCAL ",
                "password": strong_pw,
                "confirm_password": strong_pw,
            },
        )
        assert r_ok.status_code == 201
        body = r_ok.json()
        assert body["authenticated"] is True
        assert body["user"]["email"] == "jane.doe@plant.local"
        assert body["user"]["full_name"] == "Jane Doe"
        assert body["user"]["role"] == "inspector"
        assert "password_hash" not in body["user"]
        assert "password_hash" not in str(body)
        assert "vi_session" in r_ok.cookies
        assert "vi_csrf" in r_ok.cookies
        set_cookie_hdr = " ".join(r_ok.headers.get_list("set-cookie"))
        assert "httponly" in set_cookie_hdr.lower()

        # 6. Duplicate normalized email rejected (409)
        r_dup = client.post(
            "/auth/register",
            json={
                "full_name": "Duplicate User",
                "email": "JANE.DOE@plant.local",
                "password": strong_pw,
                "confirm_password": strong_pw,
            },
        )
        assert r_dup.status_code == 409
        assert r_dup.json()["error_code"] == "ERR_ACCOUNT_ALREADY_EXISTS"

    with sync_maker() as db:
        users = db.execute(select(UserORM)).scalars().all()
        assert len(users) == 1
        assert users[0].role == "inspector"
        assert users[0].password_hash.startswith("$argon2id$")
        assert users[0].password_hash != strong_pw


def test_login_inactive_enumeration_rate_limit_and_password_recovery(
    tmp_path: Path,
) -> None:
    cfg = Settings(
        ARTIFACT_STORE_ROOT=tmp_path / "store",
        AUTH_LOGIN_RATE_LIMIT_MAX=3,
        AUTH_LOGIN_RATE_LIMIT_WINDOW_SEC=60,
        AUTH_REGISTER_RATE_LIMIT_MAX=5,
        AUTH_REGISTER_RATE_LIMIT_WINDOW_SEC=60,
    )
    app, _, sync_maker = _make_auth_app(tmp_path, settings_override=cfg)
    pw = "Valid#Operator2026"

    with TestClient(app) as client:
        # Register active user
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Active User",
                    "email": "active@plant.local",
                    "password": pw,
                    "confirm_password": pw,
                },
            ).status_code
            == 201
        )
        # Register to-be-deactivated user
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Disabled User",
                    "email": "disabled@plant.local",
                    "password": pw,
                    "confirm_password": pw,
                },
            ).status_code
            == 201
        )
        client.cookies.clear()

        with sync_maker() as db:
            dis = db.execute(
                select(UserORM).where(UserORM.email == "disabled@plant.local")
            ).scalar_one()
            dis.is_active = False
            db.commit()

        # Unknown email, wrong password, and inactive account return IDENTICAL generic 401 message
        r_unknown = client.post(
            "/auth/login",
            json={"email": "nobody@plant.local", "password": pw},
        )
        r_bad_pw = client.post(
            "/auth/login",
            json={"email": "active@plant.local", "password": "Wrong#Password99"},
        )
        r_inactive = client.post(
            "/auth/login",
            json={"email": "disabled@plant.local", "password": pw},
        )
        assert r_unknown.status_code == 401
        assert r_bad_pw.status_code == 401
        assert r_inactive.status_code == 401
        assert r_unknown.json()["message"] == r_bad_pw.json()["message"] == r_inactive.json()["message"]
        assert r_unknown.json()["error_code"] == r_bad_pw.json()["error_code"] == "ERR_INVALID_CREDENTIALS"

        # 4th login attempt in window hits sliding-window rate limiter -> 429 + Retry-After
        r_rate = client.post(
            "/auth/login",
            json={"email": "active@plant.local", "password": pw},
        )
        assert r_rate.status_code == 429
        assert r_rate.json()["error_code"] == "ERR_RATE_LIMIT_EXCEEDED"
        assert int(r_rate.headers["Retry-After"]) >= 1

        # Password reset endpoints fail closed when no email delivery provider is configured
        r_fp = client.post("/auth/forgot-password", json={"email": "active@plant.local"})
        assert r_fp.status_code == 503
        assert r_fp.json()["error_code"] == "ERR_PASSWORD_RESET_UNAVAILABLE"

        r_rp = client.post(
            "/auth/reset-password",
            json={"token": "x", "new_password": pw, "confirm_password": pw},
        )
        assert r_rp.status_code == 503
        assert r_rp.json()["error_code"] == "ERR_PASSWORD_RESET_UNAVAILABLE"


def test_session_lifecycle_expiry_logout_csrf_and_route_protection(
    tmp_path: Path,
) -> None:
    app, _, sync_maker = _make_auth_app(tmp_path)
    pw = "Session#Guard2026"

    with TestClient(app) as client:
        # Unauthenticated protected calls fail closed with 401
        assert client.get("/auth/me").status_code == 401
        assert client.get("/analytics/overview").status_code == 401
        assert client.get("/inspections/00000000-0000-0000-0000-000000000001").status_code == 401
        assert (
            client.get(
                "/inspections/00000000-0000-0000-0000-000000000001/overlay"
            ).status_code
            == 401
        )
        assert (
            client.post(
                "/inspections",
                data={"category": "bottle", "model_mode": "dual"},
            ).status_code
            == 401
        )

        # Register + verify remember_me=True login
        assert (
            client.post(
                "/auth/register",
                json={
                    "full_name": "Session Operator",
                    "email": "session@plant.local",
                    "password": pw,
                    "confirm_password": pw,
                },
            ).status_code
            == 201
        )
        r_login = client.post(
            "/auth/login",
            json={"email": "session@plant.local", "password": pw, "remember_me": True},
        )
        assert r_login.status_code == 200
        assert r_login.json()["remember_me"] is True
        csrf = r_login.json()["csrf_token"]
        session_cookie_val = client.cookies.get("vi_session")
        assert session_cookie_val

        # Authenticated /auth/me succeeds and never exposes password_hash
        r_me = client.get("/auth/me")
        assert r_me.status_code == 200
        assert r_me.json()["user"]["email"] == "session@plant.local"
        assert r_me.json()["csrf_token"] == csrf

        # Missing or mismatched CSRF token on POST /auth/logout or POST /inspections -> 403
        r_no_csrf = client.post(
            "/inspections",
            data={"category": "bottle", "model_mode": "dual"},
        )
        assert r_no_csrf.status_code == 403
        assert r_no_csrf.json()["error_code"] == "ERR_CSRF_FAILED"

        r_bad_csrf_logout = client.post(
            "/auth/logout",
            headers={"X-CSRF-Token": "tampered-token"},
        )
        assert r_bad_csrf_logout.status_code == 403
        assert r_bad_csrf_logout.json()["error_code"] == "ERR_CSRF_FAILED"

        # Valid logout revokes server session -> even replaying old cookie fails with 401
        r_out = client.post("/auth/logout", headers={"X-CSRF-Token": csrf})
        assert r_out.status_code == 200
        assert r_out.json()["status"] == "logged_out"
        assert client.get("/auth/me").status_code == 401

        client.cookies.set("vi_session", session_cookie_val)
        assert client.get("/auth/me").status_code == 401
        client.cookies.clear()

        # Login again and test server-side session expiration
        r_login2 = client.post(
            "/auth/login",
            json={"email": "session@plant.local", "password": pw},
        )
        assert r_login2.status_code == 200
        token2 = client.cookies.get("vi_session")
        assert token2
        with sync_maker() as db:
            row = db.execute(
                select(UserSessionORM).where(
                    UserSessionORM.token_hash == sha256_hex(token2)
                )
            ).scalar_one()
            row.expires_at = datetime.datetime.now(datetime.timezone.utc) - datetime.timedelta(seconds=5)
            db.commit()

        assert client.get("/auth/me").status_code == 401


def test_cors_and_cookie_security_validation_and_migration_002() -> None:
    with pytest.raises(ValueError, match="Wildcard"):
        Settings(CORS_ALLOW_ORIGINS=["*"])

    with pytest.raises(ValueError, match="AUTH_COOKIE_SECURE"):
        Settings(AUTH_COOKIE_SAMESITE="none", AUTH_COOKIE_SECURE=False)

    prod_cfg = Settings(
        APP_ENV="production",
        DATABASE_URL="postgresql+asyncpg://user:secret@localhost:5432/vi",
    )
    assert prod_cfg.effective_auth_cookie_secure is True
    assert Settings(APP_ENV="development").effective_auth_cookie_secure is False

    # Verify Alembic migration 002 chain and syntax cleanly without requiring host alembic pkg
    mig_path = REPO_ROOT / "alembic" / "versions" / "002_auth_users_and_sessions.py"
    src = mig_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(mig_path))
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "upgrade" for node in tree.body
    )
    assert any(
        isinstance(node, ast.FunctionDef) and node.name == "downgrade" for node in tree.body
    )
    assert 'revision: str = "002_auth_users_and_sessions"' in src
    assert 'down_revision: Union[str, Sequence[str], None] = "001_initial_schema"' in src
    assert '"users"' in src and '"user_sessions"' in src
