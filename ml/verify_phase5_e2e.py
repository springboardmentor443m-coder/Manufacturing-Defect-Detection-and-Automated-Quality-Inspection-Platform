#!/usr/bin/env python
"""
ml/verify_phase5_e2e.py
Phase 5 Part 4 End-to-End HTTP Verification:
  1. Starts ML Inference Service (port 8001, .venv) and Backend (port 8000, system python).
  2. Checks /health on both services and prints JSON.
  3. Authenticates to backend and runs upload -> analyze -> detail flow on 3 normal
     and 3 defective images from manifest_bottle_val.csv (NEVER test-split).
  4. Prints real JSON responses and saved overlay paths, then stops both servers.
"""

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def wait_for_health(url: str, proc: subprocess.Popen, log_path: Path, timeout_s: float = 150.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            raise RuntimeError(f"Process exited early with code {proc.returncode} for {url}.\nLog:\n{log_txt[-2000:]}")
        try:
            r = httpx.get(url, timeout=3.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1.0)
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    raise RuntimeError(f"Service did not become healthy at {url} within {timeout_s}s.\nLog:\n{log_txt[-2000:]}")


def main():
    ml_proc = None
    be_proc = None
    log_dir = PROJECT_ROOT / "ml/inference_service/outputs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ml_log_p = log_dir / "e2e_ml_8001.log"
    be_log_p = log_dir / "e2e_be_8000.log"
    try:
        ml_python = str(PROJECT_ROOT / ".venv/Scripts/python.exe")
        with open(ml_log_p, "w", encoding="utf-8") as ml_f, open(be_log_p, "w", encoding="utf-8") as be_f:
            ml_proc = subprocess.Popen(
                [ml_python, "-m", "uvicorn", "ml.inference_service.app:app", "--host", "127.0.0.1", "--port", "8001"],
                cwd=str(PROJECT_ROOT),
                stdout=ml_f,
                stderr=subprocess.STDOUT,
            )
            be_proc = subprocess.Popen(
                ["python", "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000"],
                cwd=str(PROJECT_ROOT / "backend"),
                stdout=be_f,
                stderr=subprocess.STDOUT,
            )

            print("Waiting for ML Inference Service (8001) and Backend (8000)...")
            ml_health = wait_for_health("http://127.0.0.1:8001/health", ml_proc, ml_log_p, timeout_s=180.0)
            be_health = wait_for_health("http://127.0.0.1:8000/api/v1/health", be_proc, be_log_p, timeout_s=60.0)

        print("\n=== [1] ML INFERENCE SERVICE /health ===")
        print(json.dumps(ml_health, indent=2))
        print("\n=== [2] BACKEND /api/v1/health ===")
        print(json.dumps(be_health, indent=2))

        # Login to backend
        with httpx.Client(base_url="http://127.0.0.1:8000/api/v1", timeout=30.0) as client:
            login_resp = client.post(
                "/auth/login",
                json={"email": "admin@visioninspect.ai", "password": "Admin@123"},
            )
            assert login_resp.status_code == 200, f"Login failed: {login_resp.text}"
            token = login_resp.json()["access_token"]
            headers = {"Authorization": f"Bearer {token}"}

            prods = client.get("/products", headers=headers).json()
            product_id = prods[0]["id"]

            # Select 3 normal + 3 defective from VALIDATION manifest
            val_df = pd.read_csv(PROJECT_ROOT / "ml/manifests/manifest_bottle_val.csv")
            samples = pd.concat([
                val_df[val_df["is_anomaly"] == 0].head(3),
                val_df[val_df["defect_type"] == "broken_large"].head(1),
                val_df[val_df["defect_type"] == "broken_small"].head(1),
                val_df[val_df["defect_type"] == "contamination"].head(1),
            ])

            print("\n=== [3] END-TO-END HTTP UPLOAD -> ANALYZE -> DETAIL (6 VALIDATION IMAGES) ===")
            for idx, (_, row) in enumerate(samples.iterrows()):
                img_path = Path(str(row["image_path"]))
                if not img_path.is_file():
                    img_path = PROJECT_ROOT / str(row["image_path"])
                gt_lbl = "defective" if int(row["is_anomaly"]) == 1 else "normal"
                gt_dt = str(row["defect_type"])

                with open(img_path, "rb") as f:
                    up_resp = client.post(
                        "/inspections/upload",
                        headers=headers,
                        data={
                            "product_id": str(product_id),
                            "ground_truth_label": gt_lbl,
                            "ground_truth_defect_type": gt_dt,
                        },
                        files={"file": (img_path.name, f, "image/png")},
                    )
                assert up_resp.status_code == 201, f"Upload failed: {up_resp.text}"
                insp_id = up_resp.json()["id"]

                an_resp = client.post(f"/inspections/{insp_id}/analyze", headers=headers)
                assert an_resp.status_code == 200, f"Analyze failed: {an_resp.text}"

                det_resp = client.get(f"/inspections/{insp_id}", headers=headers)
                assert det_resp.status_code == 200, f"Detail failed: {det_resp.text}"
                detail = det_resp.json()

                ml_a = detail["ml_analysis"]
                print(
                    f"\n[{idx+1}] {gt_dt}/{img_path.name} -> Inspection #{insp_id} | "
                    f"Decision={ml_a['decision_raw']} (DB={detail['decision']}) | "
                    f"PC={ml_a['patchcore_score']} (flag={ml_a['patchcore_flag']}) | "
                    f"UNet={ml_a['unet_max_prob']} (flag={ml_a['unet_flag']}) | "
                    f"Area={ml_a['mask_area_px']}px ({ml_a['mask_area_percent']}%) | "
                    f"Defects={len(detail.get('defects', []))}"
                )
                print(f"    Overlays: {json.dumps(ml_a['overlays'])}")
                if idx == 0:
                    print("    Sample full detail ml_analysis JSON:")
                    print(json.dumps(ml_a, indent=4))

        print("\n[SUCCESS] Phase 5 end-to-end HTTP verification passed.")
    finally:
        for proc in (ml_proc, be_proc):
            if proc is not None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()


if __name__ == "__main__":
    main()
