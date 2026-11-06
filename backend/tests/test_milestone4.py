"""Milestone 4: security/permission matrix over the whole API, health/readiness, production safety,
response-time header, and the batched-inference optimisation (must not change results)."""

import numpy as np
import pytest

from app.core.config import Settings

# (method, path, minimum role) — every protected endpoint of the platform.
# "view" = any signed-in role, "inspect" = admin + quality engineer, "admin" = admin only.
ENDPOINTS = [
    ("GET", "/api/auth/me", "view"),
    ("GET", "/api/users", "admin"),
    ("POST", "/api/users", "admin"),
    ("PATCH", "/api/users/1", "admin"),
    ("GET", "/api/batches", "view"),
    ("GET", "/api/batches/1", "view"),
    ("POST", "/api/batches/upload", "inspect"),
    ("DELETE", "/api/batches/999999", "inspect"),
    ("PATCH", "/api/batches/1/status?new_status=open", "inspect"),
    ("GET", "/api/images/1/file", "view"),
    ("GET", "/api/images/1/thumb", "view"),
    ("GET", "/api/dataset", "view"),
    ("POST", "/api/dataset/import", "inspect"),
    ("POST", "/api/camera/capture", "inspect"),
    ("GET", "/api/dashboard/stats", "view"),
    ("GET", "/api/dashboard/detection", "view"),
    ("GET", "/api/models", "view"),
    ("POST", "/api/models/metal_disc/train", "inspect"),
    ("POST", "/api/batches/1/inspect", "inspect"),
    ("GET", "/api/images/1/pipeline", "view"),
    ("GET", "/api/reports/quality", "view"),
    ("GET", "/api/reports/quality.csv", "view"),
    ("GET", "/api/quality/config", "view"),
    ("GET", "/api/quality/review-queue", "view"),
    ("POST", "/api/quality/assessments/1/review", "view"),
    ("GET", "/api/batches/1/report", "view"),
    ("GET", "/api/analytics/defects", "view"),
    ("GET", "/api/analytics/spc", "view"),
    ("GET", "/api/reports/production", "view"),
    ("GET", "/api/reports/production.csv", "view"),
]
ALLOWED = {"view": {"admin", "engineer", "supervisor"}, "inspect": {"admin", "engineer"}, "admin": {"admin"}}


@pytest.mark.parametrize("method,path,level", ENDPOINTS)
def test_every_endpoint_requires_login(client, method, path, level):
    assert client.request(method, path).status_code == 401


@pytest.mark.parametrize("method,path,level", ENDPOINTS)
def test_role_permissions(client, admin, engineer, supervisor, method, path, level):
    """Roles outside the allowed set get 403; allowed roles are never refused for lack of permission."""
    for role, headers in (("admin", admin), ("engineer", engineer), ("supervisor", supervisor)):
        code = client.request(method, path, headers=headers).status_code
        if role in ALLOWED[level]:
            assert code != 403, f"{role} wrongly forbidden on {method} {path}"
        else:
            assert code == 403, f"{role} got {code} on {method} {path} (expected 403)"


def test_invalid_token_rejected(client):
    assert client.get("/api/auth/me", headers={"Authorization": "Bearer not.a.jwt"}).status_code == 401


def test_health_and_readiness(client):
    h = client.get("/api/health")
    assert h.status_code == 200 and h.json()["version"]
    assert "X-Response-Time" in h.headers
    r = client.get("/api/health/ready")
    body = r.json()
    assert r.status_code == 200 and body["status"] == "ready"
    assert body["checks"]["database"] == "ok" and body["checks"]["storage"] == "ok"
    assert body["checks"]["dataset_categories"] >= 1


def test_production_refuses_default_secrets():
    with pytest.raises(RuntimeError, match="JWT_SECRET"):
        Settings(environment="production").check_production_safety()
    with pytest.raises(RuntimeError, match="FIRST_ADMIN_PASSWORD"):
        Settings(environment="production", jwt_secret="x" * 40).check_production_safety()
    Settings(environment="production", jwt_secret="x" * 40, first_admin_password="S0mething-Strong!").check_production_safety()
    Settings(environment="development").check_production_safety()  # dev defaults are fine in dev


def test_aggregate_batch_summaries_match_full_load(client, engineer):
    """The SQL-aggregate batch list (Milestone 4 speed-up) must equal the row-by-row computation."""
    from sqlalchemy import select

    from app.db import SessionLocal
    from app.models import Batch
    from app.routers.batches import BATCH_LOAD, batch_out, batch_summaries

    with SessionLocal() as db:
        batches = list(db.scalars(select(Batch).options(*BATCH_LOAD)).all())
        assert batches
        fast = {b.id: b for b in batch_summaries(db, batches)}
        for b in batches:
            assert fast[b.id].model_dump() == batch_out(b).model_dump(), f"batch {b.id} differs"


def test_batched_inference_matches_single(client):
    """The Milestone 4 speed-up (8 images per forward pass + shared classifier features) must not change results."""
    import cv2

    from app.ml import service as ml
    from app.services import mvtec

    if not ml.has_model("metal_disc"):
        ml.train_category("metal_disc")
    model = ml.load_model("metal_disc")
    imgs = [cv2.imread(str(s.path)) for s in mvtec.list_samples("metal_disc", "test")[:6]]
    batched = model.predict_many(imgs)
    for img, b in zip(imgs, batched):
        single = model.predict(img)
        assert abs(single.score - b.score) < 1e-4
        assert single.is_defective == b.is_defective
        assert np.allclose(single.anomaly_map, b.anomaly_map, atol=1e-4)
        assert len(single.regions) == len(b.regions)
