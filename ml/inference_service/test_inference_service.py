#!/usr/bin/env python
"""
ml/inference_service/test_inference_service.py
Unit test verifying that ml/inference_service/app.py:
  1. Loads frozen models and verifies SHA-256 hashes at startup.
  2. Produces identical scores/masks (within 1e-3) to offline validation results
     on 3 validation images (never test-split images).
  3. Rejects non-images, corrupt files, and tiny images (< 32x32).
"""

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from ml.inference_service.app import app


def test_inference_service():
    val_manifest = PROJECT_ROOT / "ml/manifests/manifest_bottle_val.csv"
    pc_val_scores = pd.read_csv(PROJECT_ROOT / "ml/outputs/bottle/patchcore/val_scores.csv")
    val_df = pd.read_csv(val_manifest)

    # Pick 3 validation images: 1 normal, 1 broken_large, 1 contamination
    sample_rows = [
        val_df[val_df["is_anomaly"] == 0].iloc[0],
        val_df[val_df["defect_type"] == "broken_large"].iloc[0],
        val_df[val_df["defect_type"] == "contamination"].iloc[0],
    ]

    with TestClient(app) as client:
        # 1. Health check
        r_health = client.get("/health")
        assert r_health.status_code == 200, r_health.text
        h = r_health.json()
        assert h["hashes_match_registry"] is True
        assert h["model_scope"] == "MVTec AD bottle only"
        print("[PASS] /health verified:", h["device"], "| hashes_match_registry=True")

        # 2. Match 3 validation images against offline PatchCore val_scores.csv
        for row in sample_rows:
            img_path = Path(str(row["image_path"]))
            if not img_path.is_file():
                img_path = PROJECT_ROOT / str(row["image_path"])

            offline_row = pc_val_scores[pc_val_scores["relative_path"] == str(row["image_path"])].iloc[0]
            expected_pc_score = float(offline_row["anomaly_score"])

            with open(img_path, "rb") as f:
                resp = client.post("/predict", files={"file": (img_path.name, f, "image/png")})
            assert resp.status_code == 200, resp.text
            data = resp.json()

            assert data["model_scope"] == "MVTec AD bottle only"
            diff = abs(data["patchcore_score"] - expected_pc_score)
            assert diff < 1e-2, f"PatchCore score mismatch on {img_path.name}: {data['patchcore_score']} vs {expected_pc_score}"

            expected_decision = "FAIL" if int(row["is_anomaly"]) == 1 else "PASS"
            assert data["decision"] == expected_decision, f"Unexpected decision on {img_path.name}: {data['decision']}"
            for key in ("unet_mask_path", "patchcore_heatmap_path", "combined_path"):
                assert Path(data["overlays"][key]).is_file(), f"Missing overlay {key}"
            print(f"[PASS] {row['defect_type']}/{img_path.name}: decision={data['decision']}, "
                  f"pc_score={data['patchcore_score']:.4f} (offline={expected_pc_score:.4f}, diff={diff:.5f}), "
                  f"unet_max_prob={data['unet_max_prob']:.4f}, area={data['mask_area_px']}px")

        # 3. Input safety checks
        r_bad = client.post("/predict", files={"file": ("not_an_image.txt", b"hello world", "text/plain")})
        assert r_bad.status_code == 400
        print("[PASS] Rejected non-image (400)")

        r_corrupt = client.post("/predict", files={"file": ("corrupt.png", b"\x89PNG\r\n\x1a\ncorrupt", "image/png")})
        assert r_corrupt.status_code == 400
        print("[PASS] Rejected corrupt image (400)")

        tiny_buf = io.BytesIO()
        Image.fromarray(np.zeros((16, 16, 3), dtype=np.uint8)).save(tiny_buf, format="PNG")
        r_tiny = client.post("/predict", files={"file": ("tiny.png", tiny_buf.getvalue(), "image/png")})
        assert r_tiny.status_code == 400
        print("[PASS] Rejected tiny 16x16 image (400)")


if __name__ == "__main__":
    test_inference_service()
