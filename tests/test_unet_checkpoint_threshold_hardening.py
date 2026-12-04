"""Focused Phase 4D.9 tests for U-Net checkpoint loader and calibrated threshold hardening."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import pytest
import torch

from src.models.unet import (
    APPROVED_CATEGORIES,
    CalibratedThresholdError,
    CategoryMismatchError,
    InvalidCheckpointError,
    ResNet18UNet,
    TrainingConfig,
    UNetSegmentor,
    WeightStatus,
    load_calibrated_threshold,
    load_unet_checkpoint,
    save_unet_checkpoint,
)

EXPECTED_REAL_THRESHOLDS: Dict[str, float] = {
    "bottle": 0.60,
    "metal_nut": 0.55,
    "tile": 0.75,
}

EXPECTED_REAL_CHECKPOINT_SHA256: Dict[str, str] = {
    "bottle": "a88e685f99264ff32145d30191034675ea09d60aa7775a966c35172932845ff7",
    "metal_nut": "13fe2029e39a07e11fa098c070b9dba448d91c4d3aa8c165a7c3a9a13e89c551",
    "tile": "fa223a33286d2c2f972174efd11271345dc0ccc86164784988bd414c9c5a3274",
}


def _write_calibration_pair(
    reports_root: Path,
    category: str,
    *,
    val_threshold: Any = 0.65,
    sweep_threshold: Any = 0.65,
    val_cat: Any = None,
    sweep_cat: Any = None,
    val_split: str = "val",
    sweep_split: str = "val",
    val_micro_dice: float = 0.90,
    sweep_micro_dice: float = 0.90,
    cand_micro_dice: float = 0.90,
    include_cand: bool = True,
    collapsed: bool = False,
) -> Path:
    cat_dir = reports_root / category
    cat_dir.mkdir(parents=True, exist_ok=True)
    val_payload = {
        "category": category if val_cat is None else val_cat,
        "split_name": val_split,
        "threshold": val_threshold,
        "checkpoint_sha256": "dummy_ckpt_sha",
        "manifest_sha256": "dummy_val_manifest_sha",
        "metrics": {
            "threshold": val_threshold,
            "micro_dice": val_micro_dice,
        },
    }
    sweep_payload = {
        "category": category if sweep_cat is None else sweep_cat,
        "split_name": sweep_split,
        "best_threshold": sweep_threshold,
        "best_micro_dice": sweep_micro_dice,
        "candidates": (
            [
                {
                    "threshold": sweep_threshold,
                    "micro_dice": cand_micro_dice,
                    "all_background_collapse": collapsed,
                }
            ]
            if include_cand
            else [
                {
                    "threshold": 0.25,
                    "micro_dice": 0.50,
                    "all_background_collapse": False,
                }
            ]
        ),
    }
    (cat_dir / "validation_metrics.json").write_text(json.dumps(val_payload), encoding="utf-8")
    (cat_dir / "threshold_sweep.json").write_text(json.dumps(sweep_payload), encoding="utf-8")
    return cat_dir


class _EvilPickle:
    def __reduce__(self):
        return (eval, ("1+1",))


class TestCheckpointLoadingHardening:
    """Tests for WeightStatus semantics, weights_only=True, strict state_dict, and rejection paths."""

    def test_01_pretrained_vs_structural_checkpoint_provenance_semantics(self, tmp_path: Path) -> None:
        # Case A: model trained from verified pretrained ResNet18 weights
        pt_model = ResNet18UNet(category="bottle", pretrained=True)
        assert pt_model.is_pretrained is True
        assert pt_model.pretrained_initialization is True
        assert pt_model.checkpoint_weights_loaded is False
        assert pt_model.weight_status == WeightStatus.PRETRAINED_CACHED

        ckpt_pt = tmp_path / "unet_bottle_pretrained.pt"
        save_unet_checkpoint(
            pt_model,
            ckpt_pt,
            epoch=5,
            best_val_metric=0.88,
            val_threshold=0.50,
            seed=42,
            training_config=TrainingConfig(category="bottle"),
        )
        loaded_pt = load_unet_checkpoint(ckpt_pt, expected_category="bottle")
        assert loaded_pt.model.weight_status == WeightStatus.CHECKPOINT_LOADED
        assert loaded_pt.model.checkpoint_weights_loaded is True
        assert loaded_pt.model.pretrained_initialization is True
        assert loaded_pt.model.is_pretrained is False
        assert loaded_pt.pretrained_initialization is True
        assert loaded_pt.checkpoint_weights_loaded is True
        assert loaded_pt.metadata["architecture_config"]["pretrained"] is True
        assert loaded_pt.metadata["pretrained_initialization"] is True
        assert loaded_pt.metadata["checkpoint_weights_loaded"] is True
        assert loaded_pt.metadata["weight_status"] == WeightStatus.CHECKPOINT_LOADED.value
        assert loaded_pt.model.loaded_checkpoint_sha256 == loaded_pt.checkpoint_sha256

        # Case B: model trained from uninitialized weights (pretrained=False)
        raw_model = ResNet18UNet(category="tile", pretrained=False)
        assert raw_model.is_pretrained is False
        assert raw_model.pretrained_initialization is False
        assert raw_model.checkpoint_weights_loaded is False

        ckpt_raw = tmp_path / "unet_tile_uninit.pt"
        save_unet_checkpoint(
            raw_model,
            ckpt_raw,
            epoch=2,
            best_val_metric=0.45,
            val_threshold=0.50,
            seed=42,
            training_config=TrainingConfig(category="tile"),
        )
        loaded_raw = load_unet_checkpoint(ckpt_raw, expected_category="tile")
        assert loaded_raw.model.weight_status == WeightStatus.CHECKPOINT_LOADED
        assert loaded_raw.model.checkpoint_weights_loaded is True
        assert loaded_raw.model.pretrained_initialization is False
        assert loaded_raw.model.is_pretrained is False
        assert loaded_raw.pretrained_initialization is False
        assert loaded_raw.metadata["architecture_config"]["pretrained"] is False

    def test_02_missing_mismatch_and_corrupted_checkpoints_rejected(self, tmp_path: Path) -> None:
        # Missing file
        with pytest.raises(FileNotFoundError):
            load_unet_checkpoint(tmp_path / "does_not_exist.pt", expected_category="bottle")

        # Corrupted random bytes
        corrupt_p = tmp_path / "corrupt.pt"
        corrupt_p.write_bytes(b"not-a-pytorch-zip-or-pickle")
        with pytest.raises(InvalidCheckpointError):
            load_unet_checkpoint(corrupt_p, expected_category="bottle")

        # Unsafe pickle blocked by weights_only=True
        evil_p = tmp_path / "evil.pt"
        torch.save({"evil": _EvilPickle()}, evil_p)
        with pytest.raises(InvalidCheckpointError):
            load_unet_checkpoint(evil_p, expected_category="bottle")

        # Strict state_dict validation rejects missing/corrupted tensor keys
        model = ResNet18UNet(category="metal_nut", pretrained=False)
        ckpt_p = tmp_path / "unet_metal_nut.pt"
        save_unet_checkpoint(model, ckpt_p, epoch=1, best_val_metric=0.50, val_threshold=0.50)

        # Category mismatch
        with pytest.raises(CategoryMismatchError):
            load_unet_checkpoint(ckpt_p, expected_category="bottle")

        # Remove one key from state_dict and verify strict=True rejects it
        payload = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        payload["model_state_dict"].pop("head.bias")
        bad_sd_p = tmp_path / "missing_key.pt"
        torch.save(payload, bad_sd_p)
        with pytest.raises(InvalidCheckpointError, match="incompatible"):
            load_unet_checkpoint(bad_sd_p, expected_category="metal_nut")


class TestCalibratedThresholdLoadingHardening:
    """Tests for category-specific calibrated thresholds and negative/contradictory guards."""

    @pytest.mark.parametrize("category", APPROVED_CATEGORIES)
    def test_03_real_artifacts_and_checkpoints_load_with_calibrated_thresholds(self, category: str) -> None:
        ckpt_path = Path(f"artifacts/models/unet/{category}/unet_{category}.pt")
        assert ckpt_path.is_file()
        actual_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
        assert actual_sha == EXPECTED_REAL_CHECKPOINT_SHA256[category]

        # Calibrated threshold artifact load & cross-check
        calib = load_calibrated_threshold(category)
        assert calib.category == category
        assert calib.threshold == pytest.approx(EXPECTED_REAL_THRESHOLDS[category])
        assert calib.checkpoint_sha256 == EXPECTED_REAL_CHECKPOINT_SHA256[category]

        # UNetSegmentor.from_checkpoint must ignore checkpoint val_threshold=0.50 and use calibrated threshold
        segmentor = UNetSegmentor.from_checkpoint(ckpt_path, expected_category=category)
        assert segmentor.category == category
        assert segmentor.architecture == "ResNet18UNet"
        assert segmentor.threshold == pytest.approx(EXPECTED_REAL_THRESHOLDS[category])
        assert segmentor.threshold != pytest.approx(0.50)
        assert segmentor.checkpoint_sha256 == EXPECTED_REAL_CHECKPOINT_SHA256[category]
        assert segmentor.weight_status == WeightStatus.CHECKPOINT_LOADED
        assert segmentor.checkpoint_weights_loaded is True
        assert segmentor.pretrained_initialization is True
        assert segmentor.model.is_pretrained is False
        assert segmentor.schema_version == "1.0.0"
        assert "validation_metrics.json" in segmentor.threshold_source

        meta = segmentor.metadata
        assert meta["category"] == category
        assert meta["checkpoint_sha256"] == EXPECTED_REAL_CHECKPOINT_SHA256[category]
        assert meta["pretrained_initialization"] is True
        assert meta["checkpoint_weights_loaded"] is True
        assert meta["is_pretrained"] is False
        assert meta["weight_status"] == WeightStatus.CHECKPOINT_LOADED.value
        assert meta["threshold"] == pytest.approx(EXPECTED_REAL_THRESHOLDS[category])
        assert meta["checkpoint_matches_calibration_report"] is True

        # Metadata copy must not mutate internal state
        meta["category"] = "tampered"
        assert segmentor.category == category

    def test_04_missing_and_malformed_calibration_artifacts_never_fallback_to_050(self, tmp_path: Path) -> None:
        model = ResNet18UNet(category="bottle", pretrained=False)
        ckpt_p = tmp_path / "unet_bottle.pt"
        save_unet_checkpoint(model, ckpt_p, epoch=3, best_val_metric=0.80, val_threshold=0.50)

        empty_reports = tmp_path / "empty_reports"
        empty_reports.mkdir()

        # Missing calibration artifact -> must raise, NEVER silently fall back to 0.50
        with pytest.raises(CalibratedThresholdError, match="Missing calibrated"):
            load_calibrated_threshold("bottle", reports_dir=empty_reports)
        with pytest.raises(CalibratedThresholdError, match="Missing calibrated"):
            UNetSegmentor.from_checkpoint(ckpt_p, expected_category="bottle", reports_dir=empty_reports)

        # Missing threshold_sweep.json only
        partial_reports = tmp_path / "partial_reports"
        _write_calibration_pair(partial_reports, "bottle", val_threshold=0.60, sweep_threshold=0.60)
        (partial_reports / "bottle" / "threshold_sweep.json").unlink()
        with pytest.raises(CalibratedThresholdError, match="threshold_sweep.json"):
            UNetSegmentor.from_checkpoint(ckpt_p, expected_category="bottle", reports_dir=partial_reports)

        # Malformed JSON
        bad_json_reports = tmp_path / "bad_json_reports"
        cat_dir = _write_calibration_pair(bad_json_reports, "bottle")
        (cat_dir / "validation_metrics.json").write_text("{not valid json", encoding="utf-8")
        with pytest.raises(CalibratedThresholdError, match="Malformed"):
            load_calibrated_threshold("bottle", reports_dir=bad_json_reports)

    def test_05_category_mismatch_split_violation_and_contradictions_rejected(self, tmp_path: Path) -> None:
        # Wrong category in validation_metrics.json
        r1 = tmp_path / "r_wrong_cat"
        _write_calibration_pair(r1, "bottle", val_cat="tile", sweep_cat="bottle")
        with pytest.raises(CalibratedThresholdError, match="Category mismatch"):
            load_calibrated_threshold("bottle", reports_dir=r1)

        # Wrong category in threshold_sweep.json
        r2 = tmp_path / "r_wrong_sweep_cat"
        _write_calibration_pair(r2, "metal_nut", val_cat="metal_nut", sweep_cat="bottle")
        with pytest.raises(CalibratedThresholdError, match="Category mismatch"):
            load_calibrated_threshold("metal_nut", reports_dir=r2)

        # Test split artifact rejected
        r3 = tmp_path / "r_test_split"
        _write_calibration_pair(r3, "tile", val_split="test")
        with pytest.raises(CalibratedThresholdError, match="split_name"):
            load_calibrated_threshold("tile", reports_dir=r3)

        # Threshold disagreement between validation_metrics.json and threshold_sweep.json
        r4 = tmp_path / "r_threshold_diff"
        _write_calibration_pair(r4, "bottle", val_threshold=0.60, sweep_threshold=0.70)
        with pytest.raises(CalibratedThresholdError, match="contradiction"):
            load_calibrated_threshold("bottle", reports_dir=r4)

        # Metric disagreement between validation_metrics.json and threshold_sweep.json
        r5 = tmp_path / "r_metric_diff"
        _write_calibration_pair(
            r5, "bottle", val_threshold=0.60, sweep_threshold=0.60, val_micro_dice=0.89, sweep_micro_dice=0.75, cand_micro_dice=0.75
        )
        with pytest.raises(CalibratedThresholdError, match="Metric contradiction"):
            load_calibrated_threshold("bottle", reports_dir=r5)

        # Collapsed candidate rejected
        r6 = tmp_path / "r_collapsed"
        _write_calibration_pair(r6, "tile", val_threshold=0.75, sweep_threshold=0.75, collapsed=True)
        with pytest.raises(CalibratedThresholdError, match="all_background_collapse"):
            load_calibrated_threshold("tile", reports_dir=r6)

    def test_06_non_finite_out_of_range_and_explicit_override_validation(self, tmp_path: Path) -> None:
        # Non-finite & out-of-range in JSON artifacts (write raw JSON strings for NaN/Inf)
        for bad_json_val in ("NaN", "Infinity", "-Infinity", "-0.05", "1.05", "true", '"0.60"'):
            rep = tmp_path / f"rep_{abs(hash(bad_json_val))}"
            cat_dir = _write_calibration_pair(rep, "bottle")
            (cat_dir / "validation_metrics.json").write_text(
                f'{{"category": "bottle", "split_name": "val", "threshold": {bad_json_val}, '
                f'"metrics": {{"threshold": {bad_json_val}, "micro_dice": 0.9}}}}',
                encoding="utf-8",
            )
            with pytest.raises(CalibratedThresholdError):
                load_calibrated_threshold("bottle", reports_dir=rep)

        # Valid boundary values [0.0, 1.0] in calibration artifact
        rep_bound = tmp_path / "rep_boundary"
        _write_calibration_pair(rep_bound, "bottle", val_threshold=0.0, sweep_threshold=0.0)
        assert load_calibrated_threshold("bottle", reports_dir=rep_bound).threshold == 0.0

        # Explicit valid & invalid overrides on UNetSegmentor.from_checkpoint
        model = ResNet18UNet(category="tile", pretrained=False)
        ckpt_p = tmp_path / "unet_tile.pt"
        save_unet_checkpoint(model, ckpt_p, epoch=1, best_val_metric=0.7, val_threshold=0.50)

        seg_override = UNetSegmentor.from_checkpoint(ckpt_p, expected_category="tile", threshold=0.42)
        assert seg_override.threshold == pytest.approx(0.42)
        assert seg_override.threshold_source == "explicit_override"

        for bad_override in (float("nan"), float("inf"), -0.1, 1.1, True):
            with pytest.raises(CalibratedThresholdError):
                UNetSegmentor.from_checkpoint(ckpt_p, expected_category="tile", threshold=bad_override)  # type: ignore[arg-type]

        # Category isolation check in UNetSegmentor.__init__
        bottle_calib = load_calibrated_threshold("bottle")
        with pytest.raises(CategoryMismatchError):
            UNetSegmentor(model=model, threshold=0.60, calibration=bottle_calib)
