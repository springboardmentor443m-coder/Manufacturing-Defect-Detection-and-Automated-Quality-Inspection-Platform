"""Milestone 3: severity framework, QC decisions, classifier, review workflow, reports, analytics, SPC."""

import numpy as np
import pytest

from app.services import quality, severity


# ---------- severity framework (exactly the brief's formula) ----------

def test_weights_match_brief():
    assert severity.WEIGHTS == {"size": 0.30, "location": 0.25, "type": 0.25, "confidence": 0.20}


def test_brief_worked_example():
    s = (severity.WEIGHTS["size"] * 85 + severity.WEIGHTS["location"] * 90
         + severity.WEIGHTS["type"] * 95 + severity.WEIGHTS["confidence"] * 92)
    assert round(s, 2) == 90.15  # the brief prints 88; the formula gives 90.15 — Critical either way
    assert severity.level_for(s) == "critical"


@pytest.mark.parametrize("score,level", [(100, "critical"), (80, "critical"), (79.9, "high"), (60, "high"),
                                         (59.9, "medium"), (40, "medium"), (39.9, "low"), (0, "low")])
def test_level_boundaries(score, level):
    assert severity.level_for(score) == level


def test_size_score_monotonic_and_bounded():
    areas = [1e-5, 5e-4, 0.002, 0.01, 0.05, 0.2, 0.9]
    scores = [severity.size_score(a) for a in areas]
    assert scores == sorted(scores) and scores[0] >= 5 and scores[-1] == 100


def test_type_and_location_scores():
    assert severity.type_score("crack") > severity.type_score("scratch") > severity.type_score("color")
    centre = [{"x": 0.45, "y": 0.45, "w": 0.1, "h": 0.1, "peak": 90}]
    edge = [{"x": 0.0, "y": 0.45, "w": 0.1, "h": 0.1, "peak": 90}]
    assert severity.location_score("pill", centre)[0] > severity.location_score("pill", edge)[0]  # centre-critical
    assert severity.location_score("bottle", edge)[0] > severity.location_score("bottle", centre)[0]  # rim-critical
    assert severity.location_score("carpet", centre)[0] == severity.location_score("carpet", edge)[0]  # uniform


def test_low_confidence_needs_review():
    weak = severity.assess("bottle", 52, [], "scratch", 0.4)
    strong = severity.assess("bottle", 95, [{"x": 0, "y": 0, "w": .3, "h": .3, "area": .08, "peak": 95}], "broken_large", 0.97)
    assert weak["needs_review"] and not strong["needs_review"]
    assert strong["severity_level"] in ("high", "critical")


def test_area_calibration_corrects_overestimate():
    from app.ml.service import fit_area_calibration

    rng = np.random.default_rng(1)
    true = np.exp(rng.uniform(np.log(1e-3), np.log(0.1), 40))
    pred = true * 4 * np.exp(rng.normal(0, 0.2, 40))  # heatmap ~4× too big, with noise
    cal = fit_area_calibration(pred, true)
    assert cal["method"] == "log-linear" and cal["log_corr"] > 0.9
    assert cal["median_factor_error_raw"] > 3 and cal["median_factor_error_calibrated"] < 1.3
    # weak correlation → falls back to a pure scale factor
    noisy = fit_area_calibration(rng.uniform(0.01, 0.1, 40), rng.uniform(0.001, 0.01, 40))
    assert noisy["method"] == "median-ratio" and noisy["b"] == 1.0


def test_calibrated_area_lowers_size_score():
    raw = severity.assess("bottle", 90, [{"x": .3, "y": .3, "w": .3, "h": .3, "area": 0.12, "peak": 90}], "crack", 0.9)
    cal = severity.assess("bottle", 90, [{"x": .3, "y": .3, "w": .3, "h": .3, "area": 0.12, "peak": 90}], "crack", 0.9, area=0.03)
    assert cal["size_score"] < raw["size_score"] and cal["severity_score"] < raw["severity_score"]


# ---------- QC decisions & lot disposition ----------

class P:  # minimal stand-in for a PatchCore Prediction
    def __init__(self, defective, normalized=80.0, regions=None):
        self.is_defective, self.normalized, self.regions = defective, normalized, regions or []


def test_pass_decision_without_defect():
    a = quality.assess("bottle", None, None, P(False, 20))
    assert a["decision"] == "pass" and a["final_decision"] == "pass" and a["severity_level"] == "none"


def test_decision_follows_severity(monkeypatch):
    monkeypatch.setattr(quality.ml, "classify", lambda *a, **k: {"defect_type": "broken_large", "probability": 0.98, "top": []})
    big = [{"x": .2, "y": .0, "w": .5, "h": .4, "area": .12, "peak": 99}]
    a = quality.assess("bottle", None, None, P(True, 98, big))
    assert a["severity_level"] == "critical" and a["decision"] == "reject" and a["review_status"] == "not_required"
    monkeypatch.setattr(quality.ml, "classify", lambda *a, **k: {"defect_type": "color", "probability": 0.40, "top": []})
    b = quality.assess("bottle", None, None, P(True, 55, [{"x": .5, "y": .5, "w": .02, "h": .02, "area": .0004, "peak": 55}]))
    assert b["decision"] == "review" and b["review_status"] == "pending" and b["final_decision"] is None


def test_lot_disposition():
    class A:
        def __init__(self, d, lvl="none", fd=None):
            self.decision, self.final_decision, self.severity_level = d, fd, lvl
    assert quality.lot_disposition([A("pass")] * 20)["status"] == "released"
    assert quality.lot_disposition([A("pass")] * 5 + [A("review")])["status"] == "on_hold"
    assert quality.lot_disposition([A("pass")] * 5 + [A("reject", "critical")] * 2)["status"] == "rejected"
    assert quality.lot_disposition([A("pass")] * 5 + [A("rework", "high")] * 2)["status"] == "conditional"
    assert quality.lot_disposition([])["status"] == "not_inspected"


# ---------- classifier ----------

def test_cross_validation_on_separable_data():
    from app.ml.classifier import cross_validate

    rng = np.random.default_rng(0)
    X = np.concatenate([rng.normal(m, 0.3, (12, 6)) for m in (0, 3, 6)]).astype(np.float32)
    y = np.repeat([0, 1, 2], 12)
    cv = cross_validate(X, y, ["a", "b", "c"], k=4)
    assert cv["accuracy"] > 0.95 and cv["folds"] == 4 and len(cv["confusion"]) == 3


@pytest.fixture(scope="module")
def models_ready(client):
    from app.ml import service as ml

    if not ml.has_model("metal_disc"):
        ml.train_category("metal_disc")
    return ml.train_classifier("metal_disc")


def test_classifier_training(models_ready):
    assert models_ready["classes"] == ["crack", "hole", "scratch"]
    assert 0 <= models_ready["accuracy"] <= 1 and models_ready["n_samples"] == 12


# ---------- end-to-end API ----------

@pytest.fixture(scope="module")
def inspected_batch(client, engineer, models_ready):
    from app.services.inspection import inspect_batch

    b = client.post("/api/camera/capture", headers=engineer,
                    json={"category": "metal_disc", "count": 10, "defect_ratio": 0.6, "auto_inspect": False}).json()
    inspect_batch(b["id"])
    return client.get(f"/api/batches/{b['id']}", headers=engineer).json()


def test_every_inspected_image_has_assessment(inspected_batch):
    for img in inspected_batch["images"]:
        a = img["assessment"]
        assert a is not None
        if img["prediction"]["is_defective"]:
            assert a["defect_type"] in ("crack", "hole", "scratch") and 0 <= a["severity_score"] <= 100
            assert len(a["type_top"]) >= 1
        else:
            assert a["decision"] == "pass"
    assert inspected_batch["disposition"]["assessed"] == 10


def test_review_workflow(client, engineer, supervisor, inspected_batch):
    img = inspected_batch["images"][0]
    r = client.post(f"/api/quality/assessments/{img['id']}/review", headers=supervisor, json={"decision": "rework", "note": "edge chip"})
    assert r.status_code == 200 and r.json()["final_decision"] == "rework" and r.json()["review_status"] == "resolved"
    bad = client.post(f"/api/quality/assessments/{img['id']}/review", headers=supervisor, json={"decision": "maybe"})
    assert bad.status_code == 422
    q = client.get("/api/quality/review-queue?state=resolved", headers=engineer).json()
    assert any(i["id"] == img["id"] and i["reviewed_by"] == "Factory Supervisor" for i in q)


def test_inspection_report(client, supervisor, inspected_batch):
    r = client.get(f"/api/batches/{inspected_batch['id']}/report", headers=supervisor).json()
    assert len(r["parts"]) == 10 and sum(r["decisions"].values()) == 10
    assert r["disposition"]["status"] in ("released", "on_hold", "conditional", "rejected")
    assert r["ground_truth_check"]["n"] == 10 and r["recommendations"]


def test_defect_analytics_and_spc(client, supervisor, inspected_batch):
    a = client.get("/api/analytics/defects?category=metal_disc", headers=supervisor).json()
    assert a["assessed"] >= 10 and sum(a["severity_levels"].values()) == a["assessed"]
    if a["pareto"]:
        assert a["pareto"][-1]["cumulative"] == 1.0
    s = client.get("/api/analytics/spc?category=metal_disc", headers=supervisor).json()
    pts = s["charts"]["metal_disc"]["points"]
    assert pts and all(p["lcl"] <= p["center"] <= p["ucl"] for p in pts)
    assert s["status"]["metal_disc"] in ("in_control", "warning", "out_of_control")


def test_spc_flags_out_of_control():
    from app.services.analytics import _p_chart

    row = lambda i, d, c=0: {"batch_id": i, "name": f"b{i}", "created_at": f"2026-01-{i + 1:02d}", "n": 20,  # noqa: E731
                             "defective": d, "critical": c, "fails": d, "mean_severity": 50}
    rows = [row(i, 1) for i in range(10)] + [row(99, 12, 8)]
    pts, alerts = _p_chart(rows)
    assert "beyond_3sigma" in pts[-1]["signals"] and "critical_cluster" in pts[-1]["signals"]
    assert any(a["level"] == "critical" for a in alerts)
    # A slow drift (no single point beyond 3σ) is caught by the trend rule
    drift = [row(i, d) for i, d in enumerate([1, 1, 2, 2, 3, 4, 5, 6, 7])]
    pts, _ = _p_chart(drift)
    assert any("trend_6_increasing" in p["signals"] for p in pts)
    # A stair-step drift with ties (misses the strict rising-run rule) is caught by Mann–Kendall
    stairs = [row(i, d) for i, d in enumerate([0, 0, 1, 0, 1, 2, 2, 3, 3, 3, 4])]
    pts, alerts = _p_chart(stairs)
    assert any(a["rule"] == "mann_kendall_drift" for a in alerts)
    assert sum(a["rule"] == "mann_kendall_drift" for a in alerts) == 1  # raised once, not every batch
    # A stable process raises nothing
    pts, alerts = _p_chart([row(i, 2) for i in range(12)])
    assert alerts == []


def test_production_report(client, supervisor, inspected_batch):
    r = client.get("/api/reports/production?days=30", headers=supervisor).json()
    assert r["summary"]["inspected"] >= 10 and r["categories"] and r["insights"]
    c = client.get("/api/reports/production.csv", headers=supervisor)
    assert c.status_code == 200 and c.text.startswith("category,batches")
    assert client.get("/api/quality/config", headers=supervisor).json()["weights"]["size"] == 0.3
