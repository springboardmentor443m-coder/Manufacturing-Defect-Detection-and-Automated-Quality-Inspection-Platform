"""Builds and calibrates Protocol-B-isolated PatchCore models for bottle, metal_nut, and tile.

Strictly reads ONLY Protocol B train_manifest.json and val_manifest.json normal samples.
Never opens test_manifest.json, never modifies Protocol A artifacts or U-Net artifacts.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.models.patchcore.calibration import CalibrationConfig
from src.models.patchcore.model import APPROVED_CATEGORIES, PatchCoreModel
from src.models.patchcore.protocol_b import (
    DEFAULT_PROTOCOL_B_MODELS_DIR,
    DEFAULT_PROTOCOL_B_REPORTS_DIR,
    calibrate_protocol_b_patchcore,
    compute_file_sha256,
    fit_protocol_b_patchcore_model,
    load_protocol_b_calibration,
    load_protocol_b_normal_records,
    verify_train_val_disjoint_records,
)


def main() -> None:
    train_manifest = Path("data/splits/protocol_b_supervised_unet/train_manifest.json")
    val_manifest = Path("data/splits/protocol_b_supervised_unet/val_manifest.json")
    dataset_root = Path("data/raw/mvtec_ad")

    models_dir = DEFAULT_PROTOCOL_B_MODELS_DIR
    reports_dir = DEFAULT_PROTOCOL_B_REPORTS_DIR
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    fitted_models: Dict[str, PatchCoreModel] = {}
    train_records_by_cat = {}
    val_records_by_cat = {}
    model_paths: Dict[str, Path] = {}
    bank_paths: Dict[str, Path] = {}
    summary: Dict[str, Any] = {}

    val_manifest_sha = ""
    for cat in APPROVED_CATEGORIES:
        t0 = time.perf_counter()
        tr_load = load_protocol_b_normal_records(train_manifest, cat, expected_split="train")
        va_load = load_protocol_b_normal_records(val_manifest, cat, expected_split="val")
        val_manifest_sha = va_load.manifest_sha256
        verify_train_val_disjoint_records(tr_load.records, va_load.records)

        model = fit_protocol_b_patchcore_model(
            cat,
            tr_load.records,
            dataset_root,
            train_manifest_sha256=tr_load.manifest_sha256,
            sampling_ratio=0.01,
            chunk_size=256,
            scoring_strategy="max",
            random_state=42,
            batch_size=16,
            pretrained=True,
            device="cpu",
        )
        m_path = models_dir / f"patchcore_{cat}.pt"
        b_path = models_dir / f"memory_bank_{cat}.pt"
        model.save(m_path)
        model.memory_bank.save(b_path)

        # Verify secure reload (weights_only=True)
        reloaded = PatchCoreModel.load(m_path, category=cat, pretrained=False, device="cpu")
        assert reloaded.category == cat and reloaded.is_fitted

        fitted_models[cat] = model
        train_records_by_cat[cat] = tr_load.records
        val_records_by_cat[cat] = va_load.records
        model_paths[cat] = m_path
        bank_paths[cat] = b_path

        meta = model.memory_bank.get_metadata()
        summary[cat] = {
            "train_normal_images": len(tr_load.records),
            "val_normal_images": len(va_load.records),
            "source_patches": meta.extra_info.get("source_patches"),
            "coreset_patches": len(model.memory_bank),
            "sampling_ratio": 0.01,
            "random_state": 42,
            "fit_time_seconds": round(time.perf_counter() - t0, 3),
            "train_manifest_sha256": tr_load.manifest_sha256,
            "val_manifest_sha256": va_load.manifest_sha256,
            "model_path": m_path.as_posix(),
            "model_size_bytes": m_path.stat().st_size,
            "model_sha256": compute_file_sha256(m_path),
            "bank_path": b_path.as_posix(),
            "bank_size_bytes": b_path.stat().st_size,
            "bank_sha256": compute_file_sha256(b_path),
        }

    calib_res = calibrate_protocol_b_patchcore(
        fitted_models,
        val_records_by_cat,
        dataset_root,
        train_records_by_cat=train_records_by_cat,
        val_manifest_sha256=val_manifest_sha,
        val_manifest_path=val_manifest.as_posix(),
        model_artifact_paths=model_paths,
        memory_bank_paths=bank_paths,
        config=CalibrationConfig(nominal_fpr_target=0.01, quantile_method="linear"),
    )

    calib_models_path = models_dir / "calibrated_thresholds.json"
    calib_report_path = reports_dir / "patchcore_protocol_b_calibration_report.json"
    calib_res.save_json(calib_models_path)
    calib_res.save_json(calib_report_path)

    # Validate strict Protocol B threshold loading
    expected_shas = {cat: summary[cat]["model_sha256"] for cat in APPROVED_CATEGORIES}
    load_protocol_b_calibration(calib_models_path, expected_model_sha256s=expected_shas)
    load_protocol_b_calibration(calib_report_path, expected_model_sha256s=expected_shas)

    summary_path = models_dir / "generation_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Prepared Protocol-B-isolated PatchCore models and calibrations:")
    for cat in APPROVED_CATEGORIES:
        t = calib_res.category_thresholds[cat]
        print(
            f"  [{cat}] train_norm={summary[cat]['train_normal_images']}, "
            f"val_norm={t.num_calibration_samples}, coreset={summary[cat]['coreset_patches']}, "
            f"threshold={t.threshold:.6f}, model_sha={summary[cat]['model_sha256']}"
        )
    print(f"  calib_models_sha256: {compute_file_sha256(calib_models_path)}")
    print(f"  calib_report_sha256: {compute_file_sha256(calib_report_path)}")


if __name__ == "__main__":
    main()
