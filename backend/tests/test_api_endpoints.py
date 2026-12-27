"""API endpoint and upload validation tests for Milestone 3."""

import struct
import zlib

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


def _make_minimal_png(width: int = 32, height: int = 32) -> bytes:
    """Create a valid minimal RGB PNG byte stream using stdlib only."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw_scanlines = b"".join(b"\x00" + b"\x80\x80\x80" * width for _ in range(height))
    idat = zlib.compress(raw_scanlines)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def test_models_endpoint():
    with TestClient(app) as client:
        res = client.get("/models")
    assert res.status_code == 200
    data = res.json()
    assert data["supported_categories"] == ["bottle", "metal_nut", "tile"]
    model_ids = {m["id"] for m in data["models"]}
    assert model_ids == {"patchcore", "unet"}
    unet = next(m for m in data["models"] if m["id"] == "unet")
    assert unet["experimental_metrics"]["image_fpr"] == 0.85
    assert set(unet["category_details"].keys()) == {"bottle", "metal_nut", "tile"}
    assert unet["category_details"]["metal_nut"]["validated_thresholds"]["image_threshold"] == 0.50164753
    assert unet["category_details"]["metal_nut"]["validated_thresholds"]["pixel_threshold"] == 0.20414446
    assert unet["category_details"]["tile"]["validated_thresholds"]["image_threshold"] == 0.68409260
    assert unet["category_details"]["tile"]["validated_thresholds"]["pixel_threshold"] == 0.25755405
    patchcore = next(m for m in data["models"] if m["id"] == "patchcore")
    assert patchcore["category_details"]["metal_nut"]["validated_thresholds"]["image_threshold"] == 0.83518714
    assert patchcore["category_details"]["tile"]["validated_thresholds"]["image_threshold"] == 0.92241663


def test_analytics_overview_empty_db():
    with TestClient(app) as client:
        res = client.get("/analytics/overview")
    assert res.status_code == 200
    data = res.json()
    assert data["total_inspections"] >= 0
    assert "decision_breakdown" in data
    assert "daily_counts" in data


def test_inspections_list_and_not_found():
    with TestClient(app) as client:
        res = client.get("/inspections")
        assert res.status_code == 200
        assert "items" in res.json()

        missing = client.get("/inspections/insp_does_not_exist")
        assert missing.status_code == 404

        missing_overlay = client.get("/inspections/insp_does_not_exist/overlay")
        assert missing_overlay.status_code == 404


def test_upload_validation_rejects_bad_files():
    with TestClient(app) as client:
        # Unsupported file extension
        res_ext = client.post(
            "/inspections",
            data={"category": "bottle", "model_name": "patchcore"},
            files={"file": ("notes.txt", b"hello world", "text/plain")},
        )
        assert res_ext.status_code == 415

        # Corrupt PNG bytes
        res_corrupt = client.post(
            "/inspections",
            data={"category": "bottle", "model_name": "patchcore"},
            files={"file": ("broken.png", b"not-a-real-png", "image/png")},
        )
        assert res_corrupt.status_code == 400

        # Unsupported category
        png_bytes = _make_minimal_png()
        res_cat = client.post(
            "/inspections",
            data={"category": "screw", "model_name": "patchcore"},
            files={"file": ("bottle.png", png_bytes, "image/png")},
        )
        assert res_cat.status_code == 400

        # Unsupported model
        res_model = client.post(
            "/inspections",
            data={"category": "bottle", "model_name": "resnet50"},
            files={"file": ("bottle.png", png_bytes, "image/png")},
        )
        assert res_model.status_code == 400


def test_upload_valid_png_returns_503_when_artifacts_missing():
    png_bytes = _make_minimal_png()
    with TestClient(app) as client:
        res = client.post(
            "/inspections",
            data={"category": "bottle", "model_name": "patchcore"},
            files={"file": ("bottle.png", png_bytes, "image/png")},
        )
    # Until Kaggle .pth checkpoints are placed in models/bottle/, must return 503 (never fake predictions)
    assert res.status_code in (201, 503)
    if res.status_code == 503:
        assert "patchcore_bottle.pth" in res.json()["detail"]


def test_auth_login(monkeypatch):
    monkeypatch.setattr(settings, "DEMO_PASSWORD", "test-only-demo-secret")
    with TestClient(app) as client:
        ok = client.post(
            "/auth/login",
            json={
                "email": settings.DEMO_USER_EMAIL,
                "password": settings.DEMO_PASSWORD,
            },
        )
        assert ok.status_code == 200
        assert ok.json()["access_token"].startswith("vi_demo_")

        bad = client.post(
            "/auth/login",
            json={"email": settings.DEMO_USER_EMAIL, "password": "wrong-password"},
        )
        assert bad.status_code == 401

    # Empty DEMO_PASSWORD must reject login attempts rather than allowing empty-password access
    monkeypatch.setattr(settings, "DEMO_PASSWORD", "")
    with TestClient(app) as client:
        disabled = client.post(
            "/auth/login",
            json={"email": settings.DEMO_USER_EMAIL, "password": ""},
        )
        assert disabled.status_code == 401
