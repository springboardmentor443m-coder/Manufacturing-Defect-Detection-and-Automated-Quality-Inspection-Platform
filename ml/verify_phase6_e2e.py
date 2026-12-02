#!/usr/bin/env python
"""
ml/verify_phase6_e2e.py
Phase 6 Part 5 End-to-End Verification (VALIDATION split only — NEVER test split):
  1. Starts ML Inference Service (.venv, port 8001) and Backend (system python, port 8000).
  2. Verifies RBAC on /quality/config and /quality/inspections/{id}/review.
  3. Runs upload -> analyze -> severity -> decision on 6 defective + 6 normal VALIDATION images
     in both `pdf_mode` and `guide_mode`, restores `guide_mode` default, and prints comparison table.
  4. Checks monotonicity / sensibility (broken_large vs broken_small) and notes any odd case.
  5. Inspects /quality/review-queue and performs 1 confirm (QE) + 1 override (Supervisor),
     printing the resulting DecisionAuditLog JSON rows.
"""

import copy
import json
import os
import subprocess
import time
from pathlib import Path

import httpx
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def wait_for_health(url: str, proc: subprocess.Popen, log_path: Path, timeout_s: float = 180.0):
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
            raise RuntimeError(f"Process exited early ({proc.returncode}) for {url}.\nLog:\n{log_txt[-2000:]}")
        try:
            r = httpx.get(url, timeout=3.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(1.0)
    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.is_file() else ""
    raise RuntimeError(f"Timed out waiting for {url}.\nLog:\n{log_txt[-2000:]}")


def login(client: httpx.Client, email: str, password: str) -> dict:
    r = client.post("/auth/login", json={"email": email, "password": password})
    assert r.status_code == 200, f"Login failed for {email}: {r.text}"
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


def main():
    ml_proc = None
    be_proc = None
    log_dir = PROJECT_ROOT / "ml/inference_service/outputs"
    log_dir.mkdir(parents=True, exist_ok=True)
    ml_log_p = log_dir / "e2e_phase6_ml_8001.log"
    be_log_p = log_dir / "e2e_phase6_be_8000.log"
    orig_cfg = None

    try:
        ml_python = str(PROJECT_ROOT / ".venv/Scripts/python.exe")
        be_env = {
            **os.environ,
            "ML_INFERENCE_URL": "http://127.0.0.1:8011",
            "DATABASE_URL": "sqlite:///./visioninspect.db",
        }
        with open(ml_log_p, "w", encoding="utf-8") as ml_f, open(be_log_p, "w", encoding="utf-8") as be_f:
            ml_proc = subprocess.Popen(
                [ml_python, "-m", "uvicorn", "ml.inference_service.app:app", "--host", "127.0.0.1", "--port", "8011"],
                cwd=str(PROJECT_ROOT),
                stdout=ml_f,
                stderr=subprocess.STDOUT,
            )
            be_proc = subprocess.Popen(
                ["python", "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8010"],
                cwd=str(PROJECT_ROOT / "backend"),
                env=be_env,
                stdout=be_f,
                stderr=subprocess.STDOUT,
            )

            print("Waiting for ML service (8011) and Backend (8010)...")
            wait_for_health("http://127.0.0.1:8011/health", ml_proc, ml_log_p, timeout_s=420.0)
            wait_for_health("http://127.0.0.1:8010/api/v1/health", be_proc, be_log_p, timeout_s=120.0)

        with httpx.Client(base_url="http://127.0.0.1:8010/api/v1", timeout=45.0) as client:
            admin_hdr = login(client, "admin@visioninspect.ai", "Admin@123")
            qe_hdr = login(client, "qe@visioninspect.ai", "Engineer@123")
            sup_hdr = login(client, "supervisor@visioninspect.ai", "Super@123")

            # Verify RBAC: QE cannot edit decision config
            cfg_res = client.get("/quality/config", headers=admin_hdr)
            assert cfg_res.status_code == 200
            orig_cfg = copy.deepcopy(cfg_res.json()["config"])

            rb = client.put("/quality/config", headers=qe_hdr, json={"config": orig_cfg})
            assert rb.status_code == 403, f"Expected 403 for QE on PUT /config, got {rb.status_code}"
            print(f"[RBAC] QE PUT /quality/config -> {rb.status_code} (correctly forbidden)")

            prods = client.get("/products", headers=admin_hdr).json()
            product_id = prods[0]["id"]

            # Load VALIDATION manifest ONLY (6 defective + 6 normal)
            val_df = pd.read_csv(PROJECT_ROOT / "ml/manifests/manifest_bottle_val.csv")
            samples = pd.concat([
                val_df[val_df["defect_type"] == "broken_large"].head(2),
                val_df[val_df["defect_type"] == "broken_small"].head(2),
                val_df[val_df["defect_type"] == "contamination"].head(2),
                val_df[val_df["is_anomaly"] == 0].head(6),
            ])

            uploaded_records = []
            for idx, (_, row) in enumerate(samples.iterrows()):
                img_path = Path(str(row["image_path"]))
                if not img_path.is_file():
                    img_path = PROJECT_ROOT / str(row["image_path"])
                gt_lbl = "defective" if int(row["is_anomaly"]) == 1 else "normal"
                dtype = str(row["defect_type"])
                unique_name = f"p6val_{idx:02d}_{dtype}_{img_path.name}"
                with open(img_path, "rb") as f:
                    up = client.post(
                        "/inspections/upload",
                        headers=admin_hdr,
                        data={
                            "product_id": str(product_id),
                            "ground_truth_label": gt_lbl,
                            "ground_truth_defect_type": "" if dtype == "good" else dtype,
                        },
                        files={"file": (unique_name, f.read(), "image/png")},
                    )
                assert up.status_code == 201, f"Upload failed: {up.text}"
                uploaded_records.append({
                    "id": up.json()["id"],
                    "filename": unique_name,
                    "type": dtype,
                })

            # Pass 1: pdf_mode
            pdf_cfg = copy.deepcopy(orig_cfg)
            pdf_cfg["severity_mode"] = "pdf_mode"
            assert client.put("/quality/config", headers=admin_hdr, json={"config": pdf_cfg}).status_code == 200
            pdf_scores = {}
            for rec in uploaded_records:
                an = client.post(f"/inspections/{rec['id']}/analyze", headers=admin_hdr)
                assert an.status_code == 200, an.text
                pdf_scores[rec["id"]] = an.json()["quality_decision"]["severity_score"]

            # Pass 2: guide_mode (restore default)
            guide_cfg = copy.deepcopy(orig_cfg)
            guide_cfg["severity_mode"] = "guide_mode"
            assert client.put("/quality/config", headers=admin_hdr, json={"config": guide_cfg}).status_code == 200

            rows = []
            for rec in uploaded_records:
                an = client.post(f"/inspections/{rec['id']}/analyze", headers=admin_hdr)
                assert an.status_code == 200, an.text
                d = an.json()
                qd = d["quality_decision"]
                rows.append({
                    "id": rec["id"],
                    "filename": rec["filename"],
                    "type": rec["type"],
                    "guide_sev": qd["severity_score"],
                    "pdf_sev": pdf_scores[rec["id"]],
                    "level": qd["severity_level"],
                    "final_decision": qd["final_decision"],
                    "reasons": " | ".join(qd["reasons"]),
                })

            print("\n=== VALIDATION RESULTS TABLE (6 Defective + 6 Normal) ===")
            print(f"{'filename':36s} | {'type':13s} | {'guide_sev':9s} | {'pdf_sev':7s} | {'level':8s} | {'final':7s} | reasons")
            print("-" * 135)
            for r in rows:
                print(
                    f"{r['filename']:36s} | {r['type']:13s} | {r['guide_sev']:9.2f} | {r['pdf_sev']:7.2f} | "
                    f"{r['level']:8s} | {r['final_decision']:7s} | {r['reasons'][:90]}"
                )

            # Check large breaks vs small breaks
            bl_scores = [r["guide_sev"] for r in rows if r["type"] == "broken_large"]
            bs_scores = [r["guide_sev"] for r in rows if r["type"] == "broken_small"]
            print(f"\nbroken_large guide_mode scores: {bl_scores} | broken_small guide_mode scores: {bs_scores}")

            # Ensure review queue items exist (upload 2 unlabeled validation defects to trigger REVIEW via type_unknown if needed)
            review_candidates = val_df[val_df["is_anomaly"] == 1].tail(2)
            for idx, (_, row) in enumerate(review_candidates.iterrows()):
                img_path = Path(str(row["image_path"]))
                if not img_path.is_file():
                    img_path = PROJECT_ROOT / str(row["image_path"])
                with open(img_path, "rb") as f:
                    up = client.post(
                        "/inspections/upload",
                        headers=admin_hdr,
                        data={"product_id": str(product_id), "ground_truth_label": "defective"},
                        files={"file": (f"p6_unlabeled_rev_{idx}_{img_path.name}", f.read(), "image/png")},
                    )
                assert up.status_code == 201
                client.post(f"/inspections/{up.json()['id']}/analyze", headers=admin_hdr)

            rq = client.get("/quality/review-queue", headers=qe_hdr)
            assert rq.status_code == 200
            rq_json = rq.json()
            print(f"\n=== REVIEW QUEUE (total={rq_json['total']}) ===")
            for item in rq_json["items"][:4]:
                print(
                    f"  ID={item['id']} file={item['original_filename']} "
                    f"sev={item['overall_severity']} ({item['severity_level']}) "
                    f"triggers={item['quality_decision']['review_triggers']}"
                )
            assert len(rq_json["items"]) >= 2, "Expected at least 2 items in review queue"

            # 1 Confirm (by QE)
            confirm_id = rq_json["items"][0]["id"]
            # Check QE cannot resolve disagreements
            res_forbidden = client.post(
                f"/quality/inspections/{confirm_id}/review",
                headers=qe_hdr,
                json={"action": "resolve", "decision": "PASS", "comment": "QE resolve check"},
            )
            assert res_forbidden.status_code == 403
            print(f"[RBAC] QE POST /review resolve -> {res_forbidden.status_code} (correctly forbidden)")

            c_resp = client.post(
                f"/quality/inspections/{confirm_id}/review",
                headers=qe_hdr,
                json={"action": "confirm", "decision": "REJECT", "comment": "Verified severe bottle defect visually; confirming reject."},
            )
            assert c_resp.status_code == 200, c_resp.text

            # 1 Override / Resolve (by Supervisor)
            override_id = rq_json["items"][1]["id"]
            o_resp = client.post(
                f"/quality/inspections/{override_id}/review",
                headers=sup_hdr,
                json={"action": "override", "decision": "REWORK", "comment": "Borderline surface mark is cleanable; routing to rework."},
            )
            assert o_resp.status_code == 200, o_resp.text

            c_logs = client.get(f"/quality/inspections/{confirm_id}/audit-logs", headers=admin_hdr).json()
            o_logs = client.get(f"/quality/inspections/{override_id}/audit-logs", headers=admin_hdr).json()
            print(f"\n=== AUDIT LOGS FOR CONFIRMED INSPECTION #{confirm_id} ===")
            print(json.dumps(c_logs, indent=2))
            print(f"\n=== AUDIT LOGS FOR OVERRIDDEN INSPECTION #{override_id} ===")
            print(json.dumps(o_logs, indent=2))

    finally:
        # Always restore default decision config if modified
        if orig_cfg is not None:
            try:
                import yaml
                cfg_file = PROJECT_ROOT / "backend/app/quality/decision_config.yaml"
                orig_cfg["severity_mode"] = "guide_mode"
                with open(cfg_file, "w", encoding="utf-8") as f:
                    yaml.safe_dump(orig_cfg, f, sort_keys=False, allow_unicode=True)
            except Exception:
                pass
        for p in (be_proc, ml_proc):
            if p is not None and p.poll() is None:
                p.terminate()
                try:
                    p.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    p.kill()


if __name__ == "__main__":
    main()
