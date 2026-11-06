"""Milestone 2: preprocessing, metrics, PatchCore training/inference, inspection API, quality reports."""

import time

import cv2
import numpy as np
import pytest

from app.ml import metrics as M
from app.services.preprocessing import PipelineConfig, estimate_noise, extract_features, run_pipeline


# ---------- preprocessing ----------

def _part(seed=0):
    rng = np.random.default_rng(seed)
    img = np.full((300, 300, 3), 40, np.uint8)
    cv2.circle(img, (150, 150), 110, (170, 170, 175), -1)
    return np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)


def test_pipeline_stages():
    stages = run_pipeline(_part(), PipelineConfig(resize=128, denoise="median", enhance="clahe", sharpen=True))
    names = [n for n, _ in stages]
    assert names[0] == "original" and names[-1] == "edge map"
    assert "resized" in names and any("denoised" in n for n in names) and "sharpened" in names
    assert max(stages[1][1].shape[:2]) == 128


def test_pipeline_rejects_bad_config():
    with pytest.raises(ValueError):
        PipelineConfig(denoise="magic").validate()


def test_denoising_reduces_noise_estimate():
    noisy = np.clip(_part() + np.random.default_rng(1).normal(0, 12, (300, 300, 3)), 0, 255).astype(np.uint8)
    before = estimate_noise(cv2.cvtColor(noisy, cv2.COLOR_BGR2GRAY))
    after = estimate_noise(cv2.cvtColor(run_pipeline(noisy, PipelineConfig(resize=0, denoise="bilateral", enhance="none"))[-2][1], cv2.COLOR_BGR2GRAY))
    assert after < before * 0.7


def test_feature_extraction_keys():
    f = extract_features(_part())
    for k in ("brightness", "contrast", "sharpness", "noise_sigma", "entropy", "edge_density", "colorfulness", "histogram16"):
        assert k in f
    assert abs(sum(f["histogram16"]) - 1) < 1e-3


# ---------- metrics ----------

def test_auroc_and_ap():
    assert M.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert M.auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == 0.0
    assert M.auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5  # ties
    assert M.auroc([1, 1], [0.1, 0.2]) is None
    assert M.average_precision([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8]) == 1.0
    r = M.classification_report([1, 1, 0, 0], [1, 0, 1, 0])
    assert r["precision"] == 0.5 and r["recall"] == 0.5 and r["confusion"] == {"tp": 1, "fp": 1, "tn": 1, "fn": 1}


# ---------- detection end-to-end (random-weight backbone keeps tests offline) ----------

@pytest.fixture(scope="module")
def trained(client):
    from app.ml import service as ml

    m = ml.train_category("metal_disc")
    return m


def test_training_writes_model_and_metrics(trained):
    from app.ml import service as ml

    assert ml.has_model("metal_disc")
    for k in ("image_auroc", "pixel_auroc", "f1", "precision", "recall", "confusion", "image_threshold", "per_defect_type"):
        assert k in trained
    assert trained["n_test"] == 18 and trained["n_test_defective"] == 12
    assert 0 <= trained["image_auroc"] <= 1
    assert set(trained["per_defect_type"]) == {"good", "crack", "hole", "scratch"}


def test_models_endpoint(client, engineer, trained):
    r = client.get("/api/models", headers=engineer).json()
    disc = next(m for m in r["models"] if m["category"] == "metal_disc")
    assert disc["trained"] and disc["image_auroc"] is not None
    detail = client.get("/api/models/metal_disc", headers=engineer).json()
    assert detail["metrics"]["score_distribution"]["defective"]


def test_batch_inspection_and_heatmap(client, engineer, supervisor, trained):
    from app.services.inspection import inspect_batch

    b = client.post("/api/camera/capture", headers=engineer,
                    json={"category": "metal_disc", "count": 6, "defect_ratio": 0.5, "auto_inspect": False}).json()
    summary = inspect_batch(b["id"])
    assert summary["inspected"] == 6
    detail = client.get(f"/api/batches/{b['id']}", headers=supervisor).json()
    assert detail["inspected_count"] == 6 and detail["status"] == "completed"
    img = detail["images"][0]
    assert img["inspection_status"] == "inspected"
    p = img["prediction"]
    assert 0 <= p["normalized_score"] <= 100 and isinstance(p["regions"], list)
    h = client.get(f"/api/images/{img['id']}/heatmap", headers=supervisor)
    assert h.status_code == 200 and h.content[:4] == b"\x89PNG"

    stats = client.get("/api/dashboard/detection", headers=supervisor).json()
    assert stats["inspected"] >= 6 and stats["ground_truth"]["n"] >= 6
    assert len(stats["per_day"]) == 14


def test_inspect_endpoint_requires_model(client, engineer):
    up = client.post("/api/batches/upload", headers=engineer,
                     files=[("files", ("u.png", cv2.imencode(".png", _part(7))[1].tobytes(), "image/png"))],
                     data={"product_category": "no_model_cat"}).json()
    r = client.post(f"/api/batches/{up['batch']['id']}/inspect", headers=engineer)
    assert r.status_code == 409


def test_inspect_endpoint_runs_in_background(client, engineer, trained):
    imp = client.post("/api/dataset/import", headers=engineer, json={"category": "metal_disc", "split": "train", "limit": 4}).json()
    assert client.post(f"/api/batches/{imp['id']}/inspect", headers=engineer).status_code == 202
    for _ in range(100):
        d = client.get(f"/api/batches/{imp['id']}", headers=engineer).json()
        if not d["inspecting"] and d["inspected_count"] == d["image_count"]:
            break
        time.sleep(0.1)
    assert d["inspected_count"] == 4


# ---------- processing API + reports ----------

def test_pipeline_endpoint(client, engineer):
    batch = client.get("/api/batches", headers=engineer).json()[0]
    img = client.get(f"/api/batches/{batch['id']}", headers=engineer).json()["images"][0]
    r = client.get(f"/api/images/{img['id']}/pipeline?denoise=median&enhance=equalize&sharpen=true", headers=engineer)
    assert r.status_code == 200
    body = r.json()
    assert body["stages"][0]["image"].startswith("data:image/jpeg;base64,")
    assert "noise_sigma" in body["features_after"]
    assert client.get(f"/api/images/{img['id']}/pipeline?denoise=nope", headers=engineer).status_code == 422


def test_quality_report_and_csv(client, supervisor):
    r = client.get("/api/reports/quality?category=metal_disc", headers=supervisor).json()
    assert r["total_images"] > 0 and r["analysed_images"] > 0
    assert r["metrics"]["sharpness"]["stats"]["median"] > 0
    assert r["metrics"]["noise_sigma"]["histogram"]
    assert r["recommendations"]
    csv = client.get("/api/reports/quality.csv?category=metal_disc", headers=supervisor)
    assert csv.status_code == 200 and csv.text.startswith("image_id,batch_id")
    assert len(csv.text.strip().splitlines()) == r["total_images"] + 1
