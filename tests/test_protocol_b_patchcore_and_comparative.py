"""Focused Phase 4E.2A tests for Protocol-B-isolated PatchCore and Comparative Evaluation Harness."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import pytest
import torch
from PIL import Image

from src.dataset.manifest import ManifestRecord
from src.evaluation import (
    ComparativeEvaluationConfig,
    ComparativeEvaluator,
    UnauthorizedSplitError,
)
from src.models.patchcore.calibration import CalibrationConfig, InvalidCalibrationDataError
from src.models.patchcore.memory_bank import CategoryMismatchError, PatchMemoryBank
from src.models.patchcore.model import APPROVED_CATEGORIES, InvalidTrainingDataError, PatchCoreModel
from src.models.patchcore.protocol_b import (
    DEFAULT_PROTOCOL_B_MODELS_DIR,
    DEFAULT_PROTOCOL_B_REPORTS_DIR,
    EXPECTED_PROTOCOL_B_NAME,
    calibrate_protocol_b_patchcore,
    fit_protocol_b_patchcore_model,
    load_protocol_b_calibration,
    load_protocol_b_normal_records,
    verify_normal_records_isolated,
    verify_train_val_disjoint_records,
)
from src.models.unet import ResNet18UNet, UNetSegmentor, save_unet_checkpoint

PROTOCOL_A_PATCHCORE_HASHES = {
    "patchcore_bottle.pt": "856d63e06cc36ba19169486624f2d54c9e48032747d7edec0ff245d44f980b7a",
    "patchcore_metal_nut.pt": "1092f5736caae33176812e1f4358a4281fa2bf74dda754fd82f55dbc35ba67dd",
    "patchcore_tile.pt": "740977c71dcb5db672006f850561baa73e2adbcad09a13e319630caac7c108ab",
    "memory_bank_bottle.pt": "fff0461276e774f403558b866781883d31c31df6ef1f908f139690b8d0982a82",
    "memory_bank_metal_nut.pt": "8d56eb6383ff30645421d81c9a5c4ea03774613010929a58c9d25b45a2155d84",
    "memory_bank_tile.pt": "03e32a7b59229ceb3f05a9e8d17d6eb5a7257db1ab4d14d890bfe6f56d1e9109",
    "calibrated_thresholds.json": "e8cd6c59629f2f91f04fcfbbb53fc2bf0a79390df36d61123e1cd015f0918d6a",
}


def _make_synth_record(
    dataset_root: Path,
    *,
    category: str,
    split: str,
    idx: int,
    is_anomalous: bool,
    size: Tuple[int, int] = (64, 64),
    defect_box: Tuple[int, int, int, int] = (16, 16, 40, 40),
) -> ManifestRecord:
    defect_type = "scratch" if is_anomalous else "good"
    rel_img = f"{category}/{split}/{defect_type}/{idx:03d}.png"
    img_abs = dataset_root / rel_img
    img_abs.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), fill_value=(40 + idx * 7) % 200, dtype=np.uint8)
    if is_anomalous:
        x0, y0, x1, y1 = defect_box
        arr[y0:y1, x0:x1] = [245, 20, 20]
    Image.fromarray(arr, mode="RGB").save(img_abs, format="PNG")
    sha = hashlib.sha256(img_abs.read_bytes()).hexdigest()

    rel_mask = None
    if is_anomalous:
        rel_mask = f"{category}/ground_truth/{defect_type}/{idx:03d}_mask.png"
        mask_abs = dataset_root / rel_mask
        mask_abs.parent.mkdir(parents=True, exist_ok=True)
        m_arr = np.zeros((size[1], size[0]), dtype=np.uint8)
        x0, y0, x1, y1 = defect_box
        m_arr[y0:y1, x0:x1] = 255
        Image.fromarray(m_arr, mode="L").save(mask_abs, format="PNG")

    return ManifestRecord(
        image_path=rel_img,
        mask_path=rel_mask,
        category=category,
        split=split,
        defect_type=defect_type,
        is_anomalous=is_anomalous,
        image_width=size[0],
        image_height=size[1],
        image_format="PNG",
        file_size_bytes=img_abs.stat().st_size,
        image_sha256=sha,
        validation_status="VALID",
    )


class TestProtocolBPatchCoreIsolation:
    """Tests for Protocol B PatchCore fitting, calibration, determinism, and artifact separation."""

    def test_01_normal_only_enforcement_category_and_split_isolation(self, tmp_path: Path) -> None:
        tr_norm = [
            _make_synth_record(tmp_path, category="bottle", split="train", idx=i, is_anomalous=False)
            for i in range(3)
        ]
        tr_anom = _make_synth_record(tmp_path, category="bottle", split="train", idx=99, is_anomalous=True)
        wrong_cat = _make_synth_record(tmp_path, category="tile", split="train", idx=0, is_anomalous=False)
        va_norm = [
            _make_synth_record(tmp_path, category="bottle", split="val", idx=10 + i, is_anomalous=False)
            for i in range(2)
        ]
        va_anom = _make_synth_record(tmp_path, category="bottle", split="val", idx=98, is_anomalous=True)

        # Reject defective sample during fitting
        with pytest.raises(InvalidTrainingDataError, match="defective sample rejected"):
            fit_protocol_b_patchcore_model(
                "bottle", [*tr_norm, tr_anom], tmp_path, sampling_ratio=0.1, pretrained=False
            )

        # Reject foreign category
        with pytest.raises(CategoryMismatchError):
            verify_normal_records_isolated(
                [*tr_norm, wrong_cat], expected_category="bottle", expected_split="train", purpose="training"
            )

        # Reject train/val overlap
        with pytest.raises(InvalidCalibrationDataError, match="overlap"):
            verify_train_val_disjoint_records(tr_norm, [tr_norm[0], *va_norm])

        # Reject test manifest loading
        fake_test_manifest = tmp_path / "test_manifest.json"
        fake_test_manifest.write_text("{}", encoding="utf-8")
        with pytest.raises(ValueError, match="only permits 'train' or 'val'"):
            load_protocol_b_normal_records(fake_test_manifest, "bottle", expected_split="test")
        with pytest.raises(InvalidTrainingDataError, match="prohibited test manifest"):
            load_protocol_b_normal_records(fake_test_manifest, "bottle", expected_split="train")

        # Reject split mismatch and defective sample during calibration
        m = fit_protocol_b_patchcore_model(
            "bottle", tr_norm, tmp_path, sampling_ratio=0.1, pretrained=False, random_state=42
        )
        with pytest.raises(InvalidCalibrationDataError, match="Split mismatch"):
            calibrate_protocol_b_patchcore(
                {"bottle": m},
                {"bottle": [*va_norm, tr_anom]},
                tmp_path,
                train_records_by_cat={"bottle": tr_norm},
            )
        with pytest.raises(InvalidCalibrationDataError, match="defective sample rejected"):
            calibrate_protocol_b_patchcore(
                {"bottle": m},
                {"bottle": [*va_norm, va_anom]},
                tmp_path,
                train_records_by_cat={"bottle": tr_norm},
            )

    def test_02_deterministic_fitting_and_calibration_validation(self, tmp_path: Path) -> None:
        tr_norm = [
            _make_synth_record(tmp_path, category="metal_nut", split="train", idx=i, is_anomalous=False)
            for i in range(3)
        ]
        va_norm = [
            _make_synth_record(tmp_path, category="metal_nut", split="val", idx=10 + i, is_anomalous=False)
            for i in range(3)
        ]

        m1 = fit_protocol_b_patchcore_model(
            "metal_nut", tr_norm, tmp_path, sampling_ratio=0.05, pretrained=False, random_state=42
        )
        m2 = fit_protocol_b_patchcore_model(
            "metal_nut", tr_norm, tmp_path, sampling_ratio=0.05, pretrained=False, random_state=42
        )
        assert torch.equal(m1.memory_bank.embeddings, m2.memory_bank.embeddings)

        m_path = tmp_path / "patchcore_metal_nut.pt"
        b_path = tmp_path / "memory_bank_metal_nut.pt"
        m1.save(m_path)
        m1.memory_bank.save(b_path)
        m_sha = hashlib.sha256(m_path.read_bytes()).hexdigest()

        calib = calibrate_protocol_b_patchcore(
            {"metal_nut": m1},
            {"metal_nut": va_norm},
            tmp_path,
            train_records_by_cat={"metal_nut": tr_norm},
            val_manifest_sha256="va_sha_123",
            val_manifest_path="val_manifest.json",
            model_artifact_paths={"metal_nut": m_path},
            memory_bank_paths={"metal_nut": b_path},
            config=CalibrationConfig(nominal_fpr_target=0.01, quantile_method="linear"),
        )
        c_path = tmp_path / "calibrated_thresholds.json"
        calib.save_json(c_path)

        reloaded_calib = load_protocol_b_calibration(
            c_path,
            expected_model_sha256s={"metal_nut": m_sha},
            require_all_approved=False,
        )
        assert reloaded_calib.protocol == EXPECTED_PROTOCOL_B_NAME
        assert reloaded_calib.category_thresholds["metal_nut"].num_calibration_samples == 3
        assert "empirical resolution" in reloaded_calib.category_thresholds["metal_nut"].statistical_limitations

        # Reject Protocol A calibration artifact (no fallback!)
        with pytest.raises(InvalidCalibrationDataError, match="Refusing Protocol A fallback"):
            load_protocol_b_calibration("artifacts/models/patchcore/calibrated_thresholds.json")

        # Reject model SHA mismatch
        with pytest.raises(InvalidCalibrationDataError, match="Model SHA-256 mismatch"):
            load_protocol_b_calibration(
                c_path,
                expected_model_sha256s={"metal_nut": "0" * 64},
                require_all_approved=False,
            )

    def test_03_saved_protocol_b_artifacts_integrity_and_protocol_a_separation(self) -> None:
        # Verify existing Protocol A artifacts remain byte-for-byte untouched
        for fname, exp_sha in PROTOCOL_A_PATCHCORE_HASHES.items():
            p = Path("artifacts/models/patchcore") / fname
            assert p.is_file()
            assert hashlib.sha256(p.read_bytes()).hexdigest() == exp_sha

        # Verify all 3 Protocol B PatchCore models & calibration artifacts exist and pass provenance
        pb_calib_models = DEFAULT_PROTOCOL_B_MODELS_DIR / "calibrated_thresholds.json"
        pb_calib_report = DEFAULT_PROTOCOL_B_REPORTS_DIR / "patchcore_protocol_b_calibration_report.json"
        assert pb_calib_models.is_file() and pb_calib_report.is_file()

        expected_train_counts = {"bottle": 160, "metal_nut": 169, "tile": 184}
        expected_val_counts = {"bottle": 34, "metal_nut": 36, "tile": 39}

        model_shas = {}
        for cat in APPROVED_CATEGORIES:
            mp = DEFAULT_PROTOCOL_B_MODELS_DIR / f"patchcore_{cat}.pt"
            bp = DEFAULT_PROTOCOL_B_MODELS_DIR / f"memory_bank_{cat}.pt"
            assert mp.is_file() and bp.is_file()
            model_shas[cat] = hashlib.sha256(mp.read_bytes()).hexdigest()

            # Distinct from Protocol A checkpoints
            assert model_shas[cat] != PROTOCOL_A_PATCHCORE_HASHES[f"patchcore_{cat}.pt"]

            loaded_m = PatchCoreModel.load(mp, category=cat, pretrained=False)
            loaded_b = PatchMemoryBank.load(bp, expected_category=cat)
            assert loaded_m.is_fitted
            assert len(loaded_b) == len(loaded_m.memory_bank)
            extra = loaded_m.memory_bank.get_metadata().extra_info or {}
            assert extra.get("protocol") == EXPECTED_PROTOCOL_B_NAME
            assert extra.get("source_images") == expected_train_counts[cat]
            assert len(extra.get("source_image_paths", [])) == expected_train_counts[cat]
            assert len(extra.get("source_image_sha256s", [])) == expected_train_counts[cat]
            # Zero overlap with Protocol B val
            assert len(set(extra["source_image_paths"])) == expected_train_counts[cat]

        calib = load_protocol_b_calibration(pb_calib_models, expected_model_sha256s=model_shas)
        for cat in APPROVED_CATEGORIES:
            ct = calib.category_thresholds[cat]
            assert ct.num_calibration_samples == expected_val_counts[cat]
            assert ct.model_artifact_sha256 == model_shas[cat]


class TestComparativeEvaluationHarness:
    """Tests for ComparativeEvaluator split authorization, U-Net image AUROC, and aggregation."""

    def test_04_split_authorization_blocks_unauthorized_test_access(self, tmp_path: Path) -> None:
        with pytest.raises(UnauthorizedSplitError, match="allow_test_split=True"):
            ComparativeEvaluationConfig(authorized_split="test")

        evaluator = ComparativeEvaluator(ComparativeEvaluationConfig(authorized_split="val"))
        test_m = tmp_path / "test_manifest.json"
        test_m.write_text(
            json.dumps({"protocol": "protocol_b_supervised_unet", "split_name": "test", "records": []}),
            encoding="utf-8",
        )
        with pytest.raises(UnauthorizedSplitError, match="Access denied"):
            evaluator.evaluate_manifest(
                manifest_path=test_m,
                dataset_root=tmp_path,
                patchcore_models={},
                unet_segmentors={},
            )

        wrong_m = tmp_path / "val_manifest.json"
        wrong_m.write_text(
            json.dumps({"protocol": "protocol_b_supervised_unet", "split_name": "test", "records": []}),
            encoding="utf-8",
        )
        with pytest.raises(UnauthorizedSplitError, match="mismatches authorized_split"):
            evaluator.evaluate_manifest(
                manifest_path=wrong_m,
                dataset_root=tmp_path,
                patchcore_models={},
                unet_segmentors={},
            )

    def test_05_comparative_evaluation_single_class_none_and_unet_max_prob_auroc(self, tmp_path: Path) -> None:
        # Synthetic train & mixed val manifests
        tr_norm = [
            _make_synth_record(tmp_path, category="bottle", split="train", idx=i, is_anomalous=False)
            for i in range(3)
        ]
        va_recs = [
            _make_synth_record(tmp_path, category="bottle", split="val", idx=10, is_anomalous=False),
            _make_synth_record(tmp_path, category="bottle", split="val", idx=11, is_anomalous=False),
            _make_synth_record(tmp_path, category="bottle", split="val", idx=12, is_anomalous=True),
            _make_synth_record(tmp_path, category="bottle", split="val", idx=13, is_anomalous=True),
        ]
        va_manifest = tmp_path / "val_manifest.json"
        va_manifest.write_text(
            json.dumps(
                {
                    "protocol": EXPECTED_PROTOCOL_B_NAME,
                    "split_name": "val",
                    "seed": 42,
                    "total_records": len(va_recs),
                    "records": [r.__dict__ for r in va_recs],
                }
            ),
            encoding="utf-8",
        )

        # Fit synthetic PatchCore & synthetic U-Net
        pc_model = fit_protocol_b_patchcore_model(
            "bottle", tr_norm, tmp_path, sampling_ratio=0.1, pretrained=False, random_state=42
        )
        pc_path = tmp_path / "patchcore_bottle.pt"
        pc_model.save(pc_path)
        pc_calib = calibrate_protocol_b_patchcore(
            {"bottle": pc_model},
            {"bottle": va_recs[:2]},
            tmp_path,
            train_records_by_cat={"bottle": tr_norm},
            model_artifact_paths={"bottle": pc_path},
        )

        u_net = ResNet18UNet(category="bottle", pretrained=False)
        u_ckpt = tmp_path / "unet_bottle.pt"
        save_unet_checkpoint(u_net, u_ckpt, epoch=1, best_val_metric=0.5, val_threshold=0.5)
        u_seg = UNetSegmentor.from_checkpoint(u_ckpt, expected_category="bottle", threshold=0.60)

        evaluator = ComparativeEvaluator(ComparativeEvaluationConfig(authorized_split="val"))
        report = evaluator.evaluate_manifest(
            manifest_path=va_manifest,
            dataset_root=tmp_path,
            patchcore_models={"bottle": pc_model},
            unet_segmentors={"bottle": u_seg},
            patchcore_calibration=pc_calib,
            patchcore_model_paths={"bottle": pc_path},
        )

        b = report.categories["bottle"]
        assert b.patchcore.image_auroc is not None
        assert b.patchcore.pixel_auroc is not None
        assert b.patchcore.pixel_ap is not None
        assert b.patchcore.aupro is not None
        assert b.patchcore.image_threshold == pytest.approx(
            pc_calib.category_thresholds["bottle"].threshold
        )
        assert b.unet.image_score_rule == "max(probability_map)"
        assert b.unet.image_auroc is not None
        assert b.unet.aupro is not None
        assert b.unet.threshold == pytest.approx(0.60)
        assert report.macro_averages["unet"]["pixel_auroc"]["defined_categories"] == 1
        assert report.reproducibility["manifest_sha256"] is not None

        # Verify single-class normal-only split yields None for AUROC/AP/AUPRO cleanly
        res_norm_only = evaluator.evaluate_category(
            "bottle",
            patchcore_model=pc_model,
            unet_segmentor=u_seg,
            records=va_recs[:2],
            dataset_root=tmp_path,
        )
        assert res_norm_only.patchcore.image_auroc is None
        assert res_norm_only.patchcore.pixel_auroc is None
        assert res_norm_only.patchcore.aupro is None
        assert res_norm_only.unet.image_auroc is None
        assert res_norm_only.unet.pixel_auroc is None
        assert res_norm_only.unet.aupro is None
        assert res_norm_only.unet.defect_mean_dice is None
