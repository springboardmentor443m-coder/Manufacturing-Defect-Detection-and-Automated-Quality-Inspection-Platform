import io
import json
import mimetypes
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.backend.decision_engine import CombinedDecisionEngine, piecewise_linear_risk

BASE_URL = "http://127.0.0.1:8019"


def multipart_post(url: str, fields: dict, file_field: str, file_path: Path, content_type: str = None):
    boundary = f"----VisionAITest{uuid.uuid4().hex}"
    body = io.BytesIO()

    for key, val in fields.items():
        body.write(f"--{boundary}\r\n".encode())
        body.write(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode())
        body.write(f"{val}\r\n".encode())

    if content_type is None:
        content_type = mimetypes.guess_type(str(file_path))[0] or "image/png"

    data = file_path.read_bytes()
    body.write(f"--{boundary}\r\n".encode())
    body.write(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'.encode()
    )
    body.write(f"Content-Type: {content_type}\r\n\r\n".encode())
    body.write(data)
    body.write(f"\r\n--{boundary}--\r\n".encode())

    req = urllib.request.Request(
        url,
        data=body.getvalue(),
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            payload = json.loads(raw)
        except Exception:
            payload = {"raw": raw}
        return e.code, payload


def run_decision_engine_unit_tests():
    print("\n[1/3] Running CombinedDecisionEngine unit tests...")
    engine = CombinedDecisionEngine(PROJECT_ROOT)

    for cat in ("cable", "capsule", "hazelnut"):
        weights = engine.config["categories"][cat]["weights"]
        assert abs(sum(weights.values()) - 1.0) < 1e-6, f"{cat} weights don't sum to 1"
        assert all(w > 0 for w in weights.values()), f"{cat} has non-positive weight"

        # Case A: Strong GOOD agreement across all 3 models
        res_good = engine.evaluate(
            category=cat,
            classification_result={
                "prediction": "good",
                "confidence": 99.5,
                "class_probabilities": {"defective": 0.5, "good": 99.5},
            },
            segmentation_result={"defect_pixel_percentage": 0.0, "threshold": 0.5},
            patchcore_result={"anomaly_score": 0.05},
        )
        assert res_good["final_status"] == "GOOD", (cat, res_good["final_status"])
        assert 95.0 <= res_good["final_score"] <= 100.0
        assert res_good["models"]["patchcore_resnet18"]["is_probability"] is False

        # Case B: Strong DEFECTIVE agreement across all 3 models
        res_def = engine.evaluate(
            category=cat,
            classification_result={
                "prediction": "defective",
                "confidence": 99.5,
                "class_probabilities": {"defective": 99.5, "good": 0.5},
            },
            segmentation_result={"defect_pixel_percentage": 10.0, "threshold": 0.5},
            patchcore_result={"anomaly_score": 1.8},
        )
        assert res_def["final_status"] == "DEFECTIVE", (cat, res_def["final_status"])
        assert 0.0 <= res_def["final_score"] <= 5.0

        # Case C: Disagreement (ResNet18 says GOOD, PatchCore says DEFECTIVE) -> REVIEW REQUIRED
        res_disagree = engine.evaluate(
            category=cat,
            classification_result={
                "prediction": "good",
                "confidence": 98.0,
                "class_probabilities": {"defective": 2.0, "good": 98.0},
            },
            segmentation_result={"defect_pixel_percentage": 0.0, "threshold": 0.5},
            patchcore_result={"anomaly_score": 1.5},
        )
        assert res_disagree["final_status"] == "REVIEW REQUIRED", (cat, res_disagree)
        assert res_disagree["agreement"]["primary_models_agree"] is False
        assert 0.0 <= res_disagree["final_score"] <= 100.0

        # Case D: All models agree weakly / borderline -> uncertain score band -> REVIEW REQUIRED
        cat_cfg = engine.config["categories"][cat]["models"]
        res_border = engine.evaluate(
            category=cat,
            classification_result={
                "prediction": "defective",
                "confidence": cat_cfg["resnet18"]["threshold"] * 100,
                "class_probabilities": {
                    "defective": cat_cfg["resnet18"]["threshold"] * 100,
                    "good": (1 - cat_cfg["resnet18"]["threshold"]) * 100,
                },
            },
            segmentation_result={
                "defect_pixel_percentage": cat_cfg["segformer_b2"]["threshold"],
                "threshold": 0.5,
            },
            patchcore_result={
                "anomaly_score": cat_cfg["patchcore_resnet18"]["threshold"],
            },
        )
        assert res_border["final_status"] == "REVIEW REQUIRED", (cat, res_border)
        assert res_border["agreement"]["uncertain_score_band"] is True
        assert abs(res_border["final_score"] - 50.0) < 0.1

        # Case E: Score stays clamped [0, 100] for extreme out-of-range inputs
        res_ext = engine.evaluate(
            category=cat,
            classification_result={
                "prediction": "defective",
                "confidence": 100.0,
                "class_probabilities": {"defective": 100.0, "good": 0.0},
            },
            segmentation_result={"defect_pixel_percentage": 100.0, "threshold": 0.5},
            patchcore_result={"anomaly_score": 999.0},
        )
        assert 0.0 <= res_ext["final_score"] <= 100.0

        # Case F: Every single model actually shifts the combined score
        base = engine.evaluate(
            category=cat,
            classification_result={
                "prediction": "good",
                "confidence": 95.0,
                "class_probabilities": {"defective": 5.0, "good": 95.0},
            },
            segmentation_result={"defect_pixel_percentage": 0.0, "threshold": 0.5},
            patchcore_result={"anomaly_score": 0.0},
        )["final_score"]

        s_rn = engine.evaluate(
            category=cat,
            classification_result={
                "prediction": "defective",
                "confidence": 95.0,
                "class_probabilities": {"defective": 95.0, "good": 5.0},
            },
            segmentation_result={"defect_pixel_percentage": 0.0, "threshold": 0.5},
            patchcore_result={"anomaly_score": 0.0},
        )["final_score"]
        s_sg = engine.evaluate(
            category=cat,
            classification_result={
                "prediction": "good",
                "confidence": 95.0,
                "class_probabilities": {"defective": 5.0, "good": 95.0},
            },
            segmentation_result={"defect_pixel_percentage": 10.0, "threshold": 0.5},
            patchcore_result={"anomaly_score": 0.0},
        )["final_score"]
        s_pc = engine.evaluate(
            category=cat,
            classification_result={
                "prediction": "good",
                "confidence": 95.0,
                "class_probabilities": {"defective": 5.0, "good": 95.0},
            },
            segmentation_result={"defect_pixel_percentage": 0.0, "threshold": 0.5},
            patchcore_result={"anomaly_score": 1.5},
        )["final_score"]
        assert s_rn < base, f"{cat}: ResNet18 did not lower score ({s_rn} vs {base})"
        assert s_sg < base, f"{cat}: SegFormer did not lower score ({s_sg} vs {base})"
        assert s_pc < base, f"{cat}: PatchCore did not lower score ({s_pc} vs {base})"

        print(
            f"  {cat.upper()} OK | base={base:.1f}% | -RN={s_rn:.1f}% | -SG={s_sg:.1f}% | -PC={s_pc:.1f}% "
            f"| disagree={res_disagree['final_status']} ({res_disagree['final_score']:.1f}%)"
        )

    assert piecewise_linear_risk(-1.0, 0.2, 0.5, 0.8) == 0.0
    assert piecewise_linear_risk(0.5, 0.2, 0.5, 0.8) == 0.5
    assert piecewise_linear_risk(2.0, 0.2, 0.5, 0.8) == 1.0
    print("  All unit tests PASSED.")


def wait_for_server(timeout_sec: int = 30):
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{BASE_URL}/", timeout=2) as r:
                if r.status == 200:
                    return json.loads(r.read().decode("utf-8"))
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("FastAPI test server failed to start in time.")


def run_live_api_tests():
    print("\n[2/3] Starting live FastAPI server on port 8019...")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.backend.api:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8019",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    try:
        health = wait_for_server(30)
        print(f"  GET / -> 200 OK | device={health['device']} | categories={health['categories']}")

        # Test invalid category & invalid MIME type
        sample_img = next((PROJECT_ROOT / "classification_split" / "cable" / "test" / "good").glob("*.png"))
        code, body = multipart_post(
            f"{BASE_URL}/predict/combined",
            {"category": "invalid_cat"},
            "file",
            sample_img,
        )
        assert code == 400, f"Expected 400 for bad category, got {code}: {body}"
        code, body = multipart_post(
            f"{BASE_URL}/predict/combined",
            {"category": "cable"},
            "file",
            sample_img,
            content_type="text/plain",
        )
        assert code == 400, f"Expected 400 for bad MIME, got {code}: {body}"
        print("  Error handling (400 on bad category / MIME) -> OK")

        # Verify ALL THREE original endpoints still work
        for ep, expected_keys in [
            ("/predict/classification", {"model", "category", "prediction", "confidence", "class_probabilities"}),
            ("/predict/segmentation", {"model", "category", "threshold", "defect_pixel_percentage", "probability_map", "binary_mask"}),
            ("/predict/patchcore", {"model", "category", "anomaly_score", "anomaly_map"}),
        ]:
            code, body = multipart_post(f"{BASE_URL}{ep}", {"category": "cable"}, "file", sample_img)
            assert code == 200, f"{ep} failed: {code} {body}"
            assert expected_keys.issubset(body.keys()), f"{ep} missing keys: {expected_keys - set(body.keys())}"
            print(f"  Original endpoint {ep} -> 200 OK")

        # Verify /predict/combined on normal AND defective images for ALL 3 categories
        print("\n[3/3] Testing POST /predict/combined on normal & defective test images...")
        results_table = []
        for cat in ("cable", "capsule", "hazelnut"):
            good_img = sorted((PROJECT_ROOT / "classification_split" / cat / "test" / "good").glob("*.png"))[0]
            def_img = sorted((PROJECT_ROOT / "classification_split" / cat / "test" / "defective").glob("*.png"))[0]
            for true_label, img_path in [("good", good_img), ("defective", def_img)]:
                code, body = multipart_post(
                    f"{BASE_URL}/predict/combined",
                    {"category": cat},
                    "file",
                    img_path,
                )
                assert code == 200, f"{cat}/{true_label} failed: {code} {body}"
                assert body["final_status"] in {"GOOD", "DEFECTIVE", "REVIEW REQUIRED"}
                assert 0.0 <= body["final_score"] <= 100.0
                assert body["category"] == cat
                assert len(body["explanation"]) > 20
                for mk in ("resnet18", "segformer_b2", "patchcore_resnet18"):
                    assert mk in body["models"]
                assert body["models"]["patchcore_resnet18"]["is_probability"] is False
                assert len(body["models"]["segformer_b2"]["binary_mask"]) == 256
                assert len(body["models"]["patchcore_resnet18"]["anomaly_map"]) == 256

                rn = body["models"]["resnet18"]
                sg = body["models"]["segformer_b2"]
                pc = body["models"]["patchcore_resnet18"]
                results_table.append((
                    cat, true_label, img_path.name, body["final_status"],
                    body["final_score"], rn["prediction"], rn["confidence"],
                    sg["defect_pixel_percentage"], pc["anomaly_score"],
                ))
                print(
                    f"  {cat:8s} | true={true_label:9s} | file={img_path.name:28s} | "
                    f"status={body['final_status']:15s} | score={body['final_score']:6.2f}% | "
                    f"RN={rn['prediction']}({rn['confidence']:.1f}%) | "
                    f"SG={sg['defect_pixel_percentage']:.2f}% | "
                    f"PC={pc['anomaly_score']:.4f}"
                )

        print("\nALL LIVE API & COMBINED ENDPOINT TESTS PASSED!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    run_decision_engine_unit_tests()
    run_live_api_tests()
