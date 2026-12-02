"""Unit and isolated integration tests for VisionInspect AI supervised U-Net package.

Strictly separated into:
1. TestUNetUnitSuite: Fast synthetic unit tests covering architecture, pretrained weight
   governance, photometric augmentation fix, category isolation, manifest validation,
   DataLoader reproducibility, losses, metrics, collapse detection, checkpoint safety,
   evaluation sweeps, inference, and one-batch forward/loss/backward mechanics.
2. TestUNetRealDataIntegration: Isolated integration tests using ONLY Protocol B
   train_manifest.json and val_manifest.json (zero test_manifest.json access, zero training).
"""

from __future__ import annotations

import hashlib
import io
import json
import random
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pytest
import torch
from PIL import Image
from torch.utils.data import DataLoader

from src.dataset.manifest import ManifestRecord
from src.models.unet import (
    APPROVED_CATEGORIES,
    RESNET18_CHECKPOINT_SHA256,
    BCEWithDiceLoss,
    CategoryMismatchError,
    EvaluationConfig,
    InvalidCategoryError,
    InvalidCheckpointError,
    InvalidInputTensorError,
    InvalidMetricInputError,
    LossConfig,
    ManifestValidationError,
    ResNet18UNet,
    SegmentationMetricTracker,
    SoftDiceLoss,
    TrainingConfig,
    UNetCategoryDataModule,
    UNetCategoryDataset,
    UNetEvaluator,
    UNetModelConfig,
    UNetPredictionResult,
    UNetSegmentor,
    UNetTrainer,
    UNetWeightsUnavailableError,
    WeightStatus,
    create_category_dataloader,
    load_protocol_b_manifest,
    load_unet_checkpoint,
    save_unet_checkpoint,
    set_reproducible_seed,
    verify_splits_disjoint,
)
from src.preprocessing.augmentation import AugmentationConfig, SynchronizedAugmentor
from src.preprocessing.preprocessor import ImagePreprocessor


# ---------------------------------------------------------------------------
# Synthetic Fixture Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_image(
    path: Path,
    size: Tuple[int, int] = (64, 64),
    color: Tuple[int, int, int] = (40, 120, 210),
) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", size, color=color)
    img.save(path, format="PNG")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_synthetic_mask(
    path: Path,
    size: Tuple[int, int] = (64, 64),
    box: Tuple[int, int, int, int] = (12, 12, 36, 36),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0]), dtype=np.uint8)
    x0, y0, x1, y1 = box
    arr[y0:y1, x0:x1] = 255
    Image.fromarray(arr, mode="L").save(path, format="PNG")


def _make_record(
    *,
    dataset_root: Path,
    category: str,
    split: str,
    idx: int,
    is_anomalous: bool,
    size: Tuple[int, int] = (64, 64),
) -> ManifestRecord:
    defect_type = "scratch" if is_anomalous else "good"
    rel_img = f"{category}/{split}/{defect_type}/{idx:03d}.png"
    cat_salt = sum(ord(c) for c in category) % 100
    sha = _make_synthetic_image(
        dataset_root / rel_img,
        size=size,
        color=(25 + idx * 10, 80 + cat_salt, 190 - idx * 5),
    )

    rel_mask = None
    if is_anomalous:
        rel_mask = f"{category}/ground_truth/{defect_type}/{idx:03d}_mask.png"
        _make_synthetic_mask(dataset_root / rel_mask, size=size)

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
        file_size_bytes=(dataset_root / rel_img).stat().st_size,
        image_sha256=sha,
        validation_status="VALID",
    )


# =====================================================================
# 1. Synthetic Unit Tests
# =====================================================================

class TestUNetUnitSuite:
    """Comprehensive synthetic unit tests for Phase 4D.2 U-Net modules."""

    def test_01_architecture_output_shape_raw_logits_and_params(self) -> None:
        """Verifies (B, 3, 256, 256) -> (B, 1, 256, 256) raw logits and exact parameter count."""
        model = ResNet18UNet(category="bottle", pretrained=False)
        model.eval()

        summary = model.parameter_summary()
        assert summary["encoder_parameters"] == 11_176_512
        assert summary["decoder_and_head_parameters"] == 3_237_025
        assert summary["total_parameters"] == 14_413_537
        assert summary["trainable_parameters"] == 14_413_537

        torch.manual_seed(0)
        x = torch.randn(3, 3, 256, 256) * 5.0
        with torch.no_grad():
            logits = model(x)
            assert logits.shape == (3, 1, 256, 256)
            assert torch.isfinite(logits).all()

            # Verify forward returns raw unactivated logits (unbounded by sigmoid [0, 1])
            model.head.bias.fill_(5.0)
            assert model(x).min().item() > 1.0
            model.head.bias.fill_(-5.0)
            assert model(x).max().item() < 0.0

    def test_02_architecture_invalid_input_validation(self) -> None:
        """Verifies strict input rank, channel, shape, dtype, and finiteness rejection."""
        model = ResNet18UNet(category="metal_nut", pretrained=False)

        invalid_inputs = [
            "not_a_tensor",
            torch.randn(3, 256, 256),                                  # 3D rank
            torch.randn(1, 1, 256, 256),                                # wrong channels
            torch.randn(1, 3, 128, 128),                                # wrong spatial resolution
            torch.randint(0, 255, (1, 3, 256, 256), dtype=torch.uint8), # non-float
            torch.full((1, 3, 256, 256), float("nan")),                 # NaN
            torch.full((1, 3, 256, 256), float("inf")),                 # Inf
        ]
        for bad in invalid_inputs:
            with pytest.raises(InvalidInputTensorError):
                model(bad)

    def test_03_independent_category_models_and_freeze_policy(self) -> None:
        """Verifies independent weights per category and explicit freeze_encoder policy."""
        models = {
            cat: ResNet18UNet(category=cat, pretrained=False, freeze_encoder=(cat == "tile"))
            for cat in APPROVED_CATEGORIES
        }

        assert models["bottle"].parameter_summary()["trainable_parameters"] == 14_413_537
        assert models["tile"].parameter_summary()["trainable_parameters"] == 3_237_025

        # Mutate bottle weights and verify metal_nut / tile remain unchanged
        metal_w_before = models["metal_nut"].head.weight.detach().clone()
        tile_w_before = models["tile"].head.weight.detach().clone()
        with torch.no_grad():
            models["bottle"].head.weight.add_(100.0)

        assert torch.equal(models["metal_nut"].head.weight, metal_w_before)
        assert torch.equal(models["tile"].head.weight, tile_w_before)

    def test_04_pretrained_checkpoint_governance_and_sha256(self, tmp_path: Path) -> None:
        """Verifies local cached checkpoint loads cleanly and bad/missing/tampered checkpoints fail."""
        # Official local cached checkpoint must load safely
        model_pt = ResNet18UNet(category="bottle", pretrained=True)
        assert model_pt.is_pretrained
        assert model_pt.weight_status == WeightStatus.PRETRAINED_CACHED
        assert model_pt.checkpoint_sha256 == RESNET18_CHECKPOINT_SHA256

        # Missing checkpoint must raise (no network fallback)
        with pytest.raises(UNetWeightsUnavailableError, match="not found"):
            ResNet18UNet(
                category="bottle",
                pretrained=True,
                checkpoint_path=tmp_path / "missing_resnet18.pth",
            )

        # Tampered checksum checkpoint must raise
        bad_ckpt = tmp_path / "tampered.pth"
        torch.save({"dummy": torch.tensor([1.0])}, bad_ckpt)
        with pytest.raises(UNetWeightsUnavailableError, match="SHA-256 mismatch"):
            ResNet18UNet(category="bottle", pretrained=True, checkpoint_path=bad_ckpt)

        # Unsafe pickle blocked by weights_only=True even if SHA matches expected override
        class _Evil:
            def __reduce__(self):
                return (eval, ("1+1",))

        evil_ckpt = tmp_path / "evil.pth"
        torch.save({"evil": _Evil()}, evil_ckpt)
        evil_sha = hashlib.sha256(evil_ckpt.read_bytes()).hexdigest()
        cfg = UNetModelConfig(
            category="bottle",
            pretrained=True,
            checkpoint_path=str(evil_ckpt),
            expected_checkpoint_sha256=evil_sha,
        )
        with pytest.raises(UNetWeightsUnavailableError, match="Failed to load verified ResNet18"):
            ResNet18UNet(config=cfg)

    def test_05_photometric_augmentation_preserves_normalized_domain(self, tmp_path: Path) -> None:
        """Verifies photometric jitter does NOT clamp ImageNet-normalized tensors to [0, 1]."""
        img_p = tmp_path / "dark_and_bright.png"
        arr = np.zeros((64, 64, 3), dtype=np.uint8)
        arr[:32, :, :] = 10    # Dark region -> negative ImageNet normalized values (~ -1.9)
        arr[32:, :, :] = 245   # Bright region -> >1.0 ImageNet normalized values (~ +2.4)
        Image.fromarray(arr, mode="RGB").save(img_p, format="PNG")

        prep = ImagePreprocessor()
        norm_tensor = prep.preprocess(img_p).tensor
        mask_tensor = torch.zeros((1, 256, 256), dtype=torch.float32)
        mask_tensor[:, 10:40, 10:40] = 1.0

        assert norm_tensor.min().item() < -1.5
        assert norm_tensor.max().item() > 2.0

        cfg = AugmentationConfig(
            horizontal_flip_prob=0.0,
            vertical_flip_prob=0.0,
            rotation_90_prob=0.0,
            brightness_jitter=0.15,
            contrast_jitter=0.15,
            normalized_input=True,
        )
        aug = SynchronizedAugmentor(config=cfg, category="tile", seed=123)
        aug_img, aug_mask = aug.transform(norm_tensor, mask_tensor)

        # Negative dark normalized values and >1 bright highlights MUST NOT be wiped out
        assert aug_img.min().item() < -1.0
        assert aug_img.max().item() > 1.5
        assert aug_mask is not None
        assert torch.equal(aug_mask, mask_tensor)
        assert set(torch.unique(aug_mask).tolist()).issubset({0.0, 1.0})

        # Verify bottle category rules still forbid vertical flip and 90-deg rotation
        bottle_aug = SynchronizedAugmentor(
            config=AugmentationConfig(
                horizontal_flip_prob=0.0,
                vertical_flip_prob=1.0,
                rotation_90_prob=1.0,
                brightness_jitter=0.0,
                contrast_jitter=0.0,
            ),
            category="bottle",
            seed=42,
        )
        assert not bottle_aug.allow_vertical_flip
        assert not bottle_aug.allow_rotation_90
        b_img, b_mask = bottle_aug.transform(norm_tensor, mask_tensor)
        assert torch.equal(b_img, norm_tensor)
        assert torch.equal(b_mask, mask_tensor)

    def test_06_category_isolated_dataset_manifest_and_leakage_validation(self, tmp_path: Path) -> None:
        """Verifies manifest validation, category isolation, zero-mask normal samples, and binary masks."""
        recs_bottle = [
            _make_record(dataset_root=tmp_path, category="bottle", split="train", idx=0, is_anomalous=False),
            _make_record(dataset_root=tmp_path, category="bottle", split="train", idx=1, is_anomalous=True),
        ]
        recs_tile = [
            _make_record(dataset_root=tmp_path, category="tile", split="train", idx=0, is_anomalous=False),
        ]

        # Write mixed Protocol B manifest
        manifest_p = tmp_path / "train_manifest.json"
        payload = {
            "split_name": "train",
            "protocol": "protocol_b_supervised_unet",
            "seed": 42,
            "total_records": 3,
            "records": [r.__dict__ for r in (recs_bottle + recs_tile)],
        }
        manifest_p.write_text(json.dumps(payload), encoding="utf-8")

        # Strict category filter
        loaded_bottle = load_protocol_b_manifest(manifest_p, expected_category="bottle", expected_split="train")
        assert len(loaded_bottle.records) == 2
        assert all(r.category == "bottle" for r in loaded_bottle.records)

        # Reject mixed manifest when filter_by_category=False
        with pytest.raises(CategoryMismatchError):
            load_protocol_b_manifest(
                manifest_p, expected_category="bottle", filter_by_category=False
            )

        # Reject duplicate record
        dup_payload = dict(payload)
        dup_payload["records"] = [recs_bottle[0].__dict__, recs_bottle[0].__dict__]
        dup_p = tmp_path / "dup_manifest.json"
        dup_p.write_text(json.dumps(dup_payload), encoding="utf-8")
        with pytest.raises(ManifestValidationError, match="Duplicate"):
            load_protocol_b_manifest(dup_p)

        # UNetCategoryDataset rejects foreign category records
        with pytest.raises(CategoryMismatchError):
            UNetCategoryDataset(records=recs_tile, dataset_root=tmp_path, expected_category="bottle")

        # Normal zero-mask & defective binary mask verification
        ds = UNetCategoryDataset(
            records=loaded_bottle.records,
            dataset_root=tmp_path,
            expected_category="bottle",
            is_train=False,
        )
        norm_item = ds[0]
        def_item = ds[1]
        assert norm_item["image"].shape == (3, 256, 256)
        assert norm_item["mask"].shape == (1, 256, 256)
        assert torch.count_nonzero(norm_item["mask"]).item() == 0
        assert set(torch.unique(def_item["mask"]).tolist()) == {0.0, 1.0}
        assert torch.count_nonzero(def_item["mask"]).item() > 0

        # Split overlap rejection
        with pytest.raises(ManifestValidationError, match="Data leakage"):
            verify_splits_disjoint(recs_bottle, recs_bottle)

    def test_07_worker_seeded_deterministic_dataloader(self, tmp_path: Path) -> None:
        """Verifies reproducible DataLoader shuffling/augmentation with num_workers=0 and 2."""
        recs = [
            _make_record(dataset_root=tmp_path, category="metal_nut", split="train", idx=i, is_anomalous=(i % 2 == 1))
            for i in range(6)
        ]

        for n_workers in (0, 2):
            ds1 = UNetCategoryDataset(recs, tmp_path, "metal_nut", is_train=True, seed=99)
            ds2 = UNetCategoryDataset(recs, tmp_path, "metal_nut", is_train=True, seed=99)
            l1 = create_category_dataloader(ds1, batch_size=2, shuffle=True, num_workers=n_workers, seed=99)
            l2 = create_category_dataloader(ds2, batch_size=2, shuffle=True, num_workers=n_workers, seed=99)

            b1 = list(l1)
            b2 = list(l2)
            assert [b["image_path"] for b in b1] == [b["image_path"] for b in b2]
            for x1, x2 in zip(b1, b2):
                assert torch.equal(x1["image"], x2["image"])
                assert torch.equal(x1["mask"], x2["mask"])

    def test_08_loss_reference_and_normal_only_stability(self) -> None:
        """Verifies SoftDiceLoss & BCEWithDiceLoss against mathematical reference & normal-only batches."""
        logits = torch.tensor(
            [
                [[[2.0, -2.0], [-2.0, 2.0]]],    # defective sample
                [[[-5.0, -5.0], [-5.0, -5.0]]],  # good sample predicted near-zero
                [[[3.0, 3.0], [-5.0, -5.0]]],    # good sample with false positives
            ],
            dtype=torch.float32,
        )
        targets = torch.tensor(
            [
                [[[1.0, 0.0], [0.0, 1.0]]],
                [[[0.0, 0.0], [0.0, 0.0]]],
                [[[0.0, 0.0], [0.0, 0.0]]],
            ],
            dtype=torch.float32,
        )

        smooth = 1.0
        dice_loss_fn = SoftDiceLoss(smooth=smooth)
        loss_val = dice_loss_fn(logits, targets)

        # Independent pure-PyTorch reference calculation
        probs = torch.sigmoid(logits)
        expected_losses = []
        for b in range(3):
            p = probs[b].flatten()
            y = targets[b].flatten()
            dice = (2.0 * (p * y).sum() + smooth) / (p.sum() + y.sum() + smooth)
            expected_losses.append(1.0 - dice)
        ref_dice = torch.stack(expected_losses).mean()
        assert torch.allclose(loss_val, ref_dice, atol=1e-6)

        # Normal-only batch: false-positive logits MUST yield higher loss than near-zero logits
        normal_target = torch.zeros((1, 1, 8, 8), dtype=torch.float32)
        clean_loss = dice_loss_fn(torch.full((1, 1, 8, 8), -8.0), normal_target)
        fp_loss = dice_loss_fn(torch.full((1, 1, 8, 8), +2.0), normal_target)
        assert torch.isfinite(clean_loss) and torch.isfinite(fp_loss)
        assert fp_loss.item() > clean_loss.item() + 0.5

        # Composite loss finite check and invalid input checks
        composite = BCEWithDiceLoss(LossConfig(bce_weight=0.5, dice_weight=0.5))
        comp_out = composite.forward_detailed(logits, targets)
        assert torch.allclose(comp_out.total_loss, 0.5 * comp_out.bce_loss + 0.5 * comp_out.dice_loss)

        with pytest.raises(InvalidInputTensorError):
            composite(torch.full((1, 1, 4, 4), float("nan")), torch.zeros((1, 1, 4, 4)))

    def test_09_metrics_correctness_and_collapse_saturation_detection(self) -> None:
        """Verifies TP/FP/FN metrics, single-class ranking None, collapse & saturation flags."""
        # Sample 1 (defective): GT top-left 2x2=1, pred overlaps 1 pixel + 1 FP -> TP=1, FP=1, FN=3, TN=11
        # Sample 2 (normal): GT all 0, pred has 2 FP -> FP=2, TN=14
        t1 = torch.zeros((1, 1, 4, 4)); t1[:, :, 0:2, 0:2] = 1.0
        p1 = torch.zeros((1, 1, 4, 4)); p1[:, :, 0, 0] = 0.9; p1[:, :, 3, 3] = 0.8
        t2 = torch.zeros((1, 1, 4, 4))
        p2 = torch.zeros((1, 1, 4, 4)); p2[:, :, 0, 0:2] = 0.7

        tracker = SegmentationMetricTracker(threshold=0.5, compute_ranking_metrics=True)
        tracker.update(torch.cat([p1, p2], dim=0), torch.cat([t1, t2], dim=0), from_logits=False)
        res = tracker.compute()

        assert res.tp == 1 and res.fp == 3 and res.fn == 3 and res.tn == 25
        assert res.micro_dice == pytest.approx(2 * 1 / (2 * 1 + 3 + 3))
        assert res.micro_iou == pytest.approx(1 / (1 + 3 + 3))
        assert res.pixel_precision == pytest.approx(1 / 4)
        assert res.pixel_recall == pytest.approx(1 / 4)
        assert res.normal_fp_area_pct == pytest.approx((2 / 16) * 100.0)
        assert res.pixel_auroc is not None and res.pixel_ap is not None
        assert not res.all_background_collapse
        assert not res.all_one_saturation

        # All-background collapse check
        collapse_tracker = SegmentationMetricTracker(threshold=0.5)
        collapse_tracker.update(torch.zeros((1, 1, 8, 8)), torch.ones((1, 1, 8, 8)) * 1.0, from_logits=False)
        col_res = collapse_tracker.compute()
        assert col_res.all_background_collapse is True
        assert any("ALL_BACKGROUND_COLLAPSE" in w for w in col_res.warnings)

        # All-one saturation check + single-class normal ranking metrics == None
        sat_tracker = SegmentationMetricTracker(threshold=0.5, compute_ranking_metrics=True)
        sat_tracker.update(torch.ones((1, 1, 8, 8)), torch.zeros((1, 1, 8, 8)), from_logits=False)
        sat_res = sat_tracker.compute()
        assert sat_res.all_one_saturation is True
        assert sat_res.pixel_auroc is None
        assert sat_res.pixel_ap is None

    def test_10_checkpoint_integrity_unsafe_pickle_and_category_mismatch(self, tmp_path: Path) -> None:
        """Verifies atomic save/load roundtrip, category isolation, and unsafe pickle blocking."""
        model = ResNet18UNet(category="bottle", pretrained=False)
        model.eval()
        x = torch.randn(1, 3, 256, 256)
        with torch.no_grad():
            ref_logits = model(x)

        ckpt_p = tmp_path / "unet_bottle.pt"
        save_unet_checkpoint(
            model,
            ckpt_p,
            epoch=7,
            best_val_metric=0.72,
            val_threshold=0.45,
            seed=42,
            training_config=TrainingConfig(category="bottle"),
            train_manifest_sha256="tr_sha",
            val_manifest_sha256="va_sha",
        )

        # Roundtrip load
        loaded = load_unet_checkpoint(ckpt_p, expected_category="bottle")
        assert loaded.metadata["epoch"] == 7
        assert loaded.metadata["val_threshold"] == pytest.approx(0.45)
        loaded.model.eval()
        with torch.no_grad():
            assert torch.equal(loaded.model(x), ref_logits)

        # Category mismatch rejection
        with pytest.raises(CategoryMismatchError):
            load_unet_checkpoint(ckpt_p, expected_category="metal_nut")

        # Unsafe pickle rejection
        class _BadPickle:
            def __reduce__(self):
                return (eval, ("1+1",))

        bad_p = tmp_path / "evil_ckpt.pt"
        torch.save({"bad": _BadPickle()}, bad_p)
        with pytest.raises(InvalidCheckpointError):
            load_unet_checkpoint(bad_p)

    def test_11_evaluation_sweep_inference_determinism_and_one_batch_step(self, tmp_path: Path) -> None:
        """Verifies threshold sweep, UNetSegmentor determinism, and 1-batch train/val step."""
        set_reproducible_seed(42)
        recs_tr = [
            _make_record(dataset_root=tmp_path, category="tile", split="train", idx=0, is_anomalous=False),
            _make_record(dataset_root=tmp_path, category="tile", split="train", idx=1, is_anomalous=True),
        ]
        recs_va = [
            _make_record(dataset_root=tmp_path, category="tile", split="val", idx=0, is_anomalous=False),
            _make_record(dataset_root=tmp_path, category="tile", split="val", idx=1, is_anomalous=True),
        ]
        ds_tr = UNetCategoryDataset(recs_tr, tmp_path, "tile", is_train=True, seed=42)
        ds_va = UNetCategoryDataset(recs_va, tmp_path, "tile", is_train=False, seed=42)
        l_tr = create_category_dataloader(ds_tr, batch_size=2, shuffle=False, seed=42)
        l_va = create_category_dataloader(ds_va, batch_size=2, shuffle=False, seed=42)

        model = ResNet18UNet(category="tile", pretrained=False)
        cfg = TrainingConfig(category="tile", max_epochs=1, batch_size=2, seed=42)
        trainer = UNetTrainer(model, cfg)

        w_before = model.head.weight.detach().clone()
        tr_loss, tr_bce, tr_dice = trainer.train_one_epoch(l_tr)
        va_loss, va_bce, va_dice, va_metrics = trainer.validate_epoch(l_va)
        assert np.isfinite(tr_loss) and np.isfinite(va_loss)
        assert not torch.equal(model.head.weight, w_before)

        # Validation threshold sweep (rejects test split)
        evaluator = UNetEvaluator(EvaluationConfig(threshold_min=0.3, threshold_max=0.7, threshold_step=0.2))
        with pytest.raises(ValueError, match="NEVER run on test data"):
            evaluator.sweep_validation_thresholds(model, l_va, split_name="test")
        sweep = evaluator.sweep_validation_thresholds(model, l_va, split_name="val")
        assert 0.3 <= sweep.best_threshold <= 0.7

        # Inference interface & determinism
        ckpt_p = tmp_path / "unet_tile.pt"
        save_unet_checkpoint(model, ckpt_p, epoch=1, best_val_metric=va_metrics.micro_dice, val_threshold=sweep.best_threshold)
        segmentor = UNetSegmentor.from_checkpoint(ckpt_p, expected_category="tile")

        pil_img = Image.new("RGB", (300, 300), color=(90, 90, 90))
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        res1 = segmentor.predict(pil_img, category="tile")
        res2 = segmentor.predict(buf.getvalue(), category="tile")
        assert isinstance(res1, UNetPredictionResult)
        assert res1.category == "tile"
        assert tuple(res1.probability_map.shape) == (256, 256)
        assert tuple(res1.binary_mask.shape) == (256, 256)
        assert set(torch.unique(res1.binary_mask).tolist()).issubset({0.0, 1.0})
        assert torch.allclose(res1.probability_map, res2.probability_map, atol=1e-6)

        with pytest.raises(CategoryMismatchError):
            segmentor.predict(pil_img, category="bottle")


# =====================================================================
# 2. Isolated Real-Data Integration Tests (Train/Val ONLY; ZERO Test)
# =====================================================================

class TestUNetRealDataIntegration:
    """Isolated integration checks on actual Protocol B train/val manifests and cached ResNet18."""

    EXPECTED_COUNTS = {
        "bottle": (204, 43),
        "metal_nut": (234, 49),
        "tile": (243, 52),
    }

    @pytest.mark.parametrize("category", APPROVED_CATEGORIES)
    def test_protocol_b_train_val_pipeline_and_single_forward_loss(self, category: str) -> None:
        """Loads real Protocol B train/val slices and runs 1 forward + loss check without training."""
        train_manifest = Path("data/splits/protocol_b_supervised_unet/train_manifest.json")
        val_manifest = Path("data/splits/protocol_b_supervised_unet/val_manifest.json")
        dataset_root = Path("data/raw/mvtec_ad")

        tr_res = load_protocol_b_manifest(train_manifest, expected_category=category, expected_split="train")
        va_res = load_protocol_b_manifest(val_manifest, expected_category=category, expected_split="val")
        verify_splits_disjoint(tr_res.records, va_res.records)

        exp_tr, exp_va = self.EXPECTED_COUNTS[category]
        assert len(tr_res.records) == exp_tr
        assert len(va_res.records) == exp_va
        assert all(r.category == category for r in tr_res.records)
        assert all(r.category == category for r in va_res.records)

        # Pick 2 normal + 2 defective samples from train & val (zero test data accessed)
        tr_slice = (
            [r for r in tr_res.records if not r.is_anomalous][:2]
            + [r for r in tr_res.records if r.is_anomalous][:2]
        )
        va_slice = (
            [r for r in va_res.records if not r.is_anomalous][:2]
            + [r for r in va_res.records if r.is_anomalous][:2]
        )

        ds_tr = UNetCategoryDataset(tr_slice, dataset_root, expected_category=category, is_train=True, seed=42)
        ds_va = UNetCategoryDataset(va_slice, dataset_root, expected_category=category, is_train=False, seed=42)

        # Verify normal vs defective mask semantics & normalized values under augmentation
        assert torch.count_nonzero(ds_tr[0]["mask"]).item() == 0
        assert torch.count_nonzero(ds_tr[2]["mask"]).item() > 0
        assert set(torch.unique(ds_tr[2]["mask"]).tolist()) == {0.0, 1.0}
        assert ds_tr[0]["image"].min().item() < 0.0 or ds_tr[0]["image"].max().item() > 1.0

        loader_va = create_category_dataloader(ds_va, batch_size=4, shuffle=False, seed=42)
        batch = next(iter(loader_va))
        assert batch["image"].shape == (4, 3, 256, 256)
        assert batch["mask"].shape == (4, 1, 256, 256)

        # Pretrained ResNet18UNet 1-batch forward + loss check (eval, no_grad, zero training)
        model = ResNet18UNet(category=category, pretrained=True)
        model.eval()
        criterion = BCEWithDiceLoss()
        with torch.no_grad():
            logits = model(batch["image"])
            loss_out = criterion.forward_detailed(logits, batch["mask"])

        assert logits.shape == (4, 1, 256, 256)
        assert torch.isfinite(logits).all()
        assert torch.isfinite(loss_out.total_loss)
