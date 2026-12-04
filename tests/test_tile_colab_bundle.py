"""Focused tests for Phase 4D.5 Tile U-Net Colab bundle, derived manifests, notebook, and regression safety."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pytest
import torch

from scripts.prepare_colab_tile_bundle import (
    RESNET18_EXPECTED_SHA256,
    build_colab_tile_bundle,
    verify_archive_path_safe,
)
from src.models.unet import UNetCategoryDataModule, verify_splits_disjoint


BUNDLE_ZIP = Path("colab_bundle/visioninspect_unet_tile_colab.zip")
NOTEBOOK_PATH = Path("notebooks/unet/colab_tile_training.ipynb")
GUIDE_PATH = Path("notebooks/unet/COLAB_TILE_TRAINING_GUIDE.md")

BOTTLE_ZIP = Path("colab_bundle/visioninspect_unet_colab.zip")
METAL_NUT_ZIP = Path("colab_bundle/visioninspect_unet_metal_nut_colab.zip")


class TestTileColabBundle:
    """Integrity, category isolation, and test-data firewall checks for Tile Colab setup."""

    def test_01_bundle_notebook_and_existing_bundles_exist(self) -> None:
        assert BUNDLE_ZIP.is_file(), f"Missing Tile bundle ZIP: {BUNDLE_ZIP}"
        assert NOTEBOOK_PATH.is_file(), f"Missing Tile notebook: {NOTEBOOK_PATH}"
        assert GUIDE_PATH.is_file(), f"Missing Tile guide: {GUIDE_PATH}"
        # Existing Bottle & Metal Nut bundle regression protection
        assert BOTTLE_ZIP.is_file(), f"Bottle bundle missing: {BOTTLE_ZIP}"
        assert METAL_NUT_ZIP.is_file(), f"Metal Nut bundle missing: {METAL_NUT_ZIP}"

    def test_02_strict_path_and_name_exclusions(self) -> None:
        """Verifies zero test_manifest, bottle, metal_nut, patchcore, .env, .git, or secrets in ZIP."""
        forbidden_tokens = (
            ".git",
            ".env",
            "__pycache__",
            ".pytest_cache",
            "patchcore",
            "test_manifest",
            "bottle",
            "metal_nut",
            ".secret",
            ".pem",
            ".key",
        )
        with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
            names = zf.namelist()
            assert len(names) > 0
            for arc_name in names:
                lower = arc_name.lower()
                for tok in forbidden_tokens:
                    assert tok not in lower, f"Forbidden token '{tok}' found in archive entry '{arc_name}'"

        with pytest.raises(ValueError, match="Security/isolation violation"):
            verify_archive_path_safe("data/splits/protocol_b_supervised_unet/test_manifest.json")
        with pytest.raises(ValueError, match="Security/isolation violation"):
            verify_archive_path_safe("data/raw/mvtec_ad/bottle/train/good/000.png")
        with pytest.raises(ValueError, match="Security/isolation violation"):
            verify_archive_path_safe("data/raw/mvtec_ad/metal_nut/train/good/000.png")

    def test_03_bundle_manifest_checksums_counts_and_derived_manifests(self) -> None:
        """Verifies all SHA-256 checksums, exact verified Tile counts (243/52), and derived manifests."""
        with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
            names = set(zf.namelist())
            assert "bundle_manifest.json" in names
            bm = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))

            assert bm["category"] == "tile"
            assert bm["protocol"] == "protocol_b_supervised_unet"
            assert bm["resnet18_checkpoint_sha256"] == RESNET18_EXPECTED_SHA256
            assert bm["asset_counts"] == {
                "train_images": 243,
                "train_good": 184,
                "train_defective": 59,
                "train_masks": 59,
                "val_images": 52,
                "val_good": 39,
                "val_defective": 13,
                "val_masks": 13,
            }
            assert len(bm["files"]) + 1 == len(names)

            # Verify every archived file's byte size and SHA-256
            for entry in bm["files"]:
                raw = zf.read(entry["path"])
                assert len(raw) == entry["size_bytes"]
                assert hashlib.sha256(raw).hexdigest() == entry["sha256"]

            # Verify derived manifests contain ONLY tile records + source SHA-256 provenance
            expected_meta = [
                ("train", 243, 184, 59, 681),
                ("val", 52, 39, 13, 144),
            ]
            for sp, exp_n, exp_good, exp_def, src_tot in expected_meta:
                m_rel = f"data/splits/protocol_b_supervised_unet/{sp}_manifest.json"
                m_data = json.loads(zf.read(m_rel).decode("utf-8"))
                assert m_data["split_name"] == sp
                assert m_data["total_records"] == exp_n
                assert len(m_data["records"]) == exp_n
                assert all(r["category"] == "tile" for r in m_data["records"])
                assert sum(1 for r in m_data["records"] if not r["is_anomalous"]) == exp_good
                assert sum(1 for r in m_data["records"] if r["is_anomalous"]) == exp_def

                fmeta = m_data["filtering_metadata"]
                assert fmeta["derived_manifest"] is True
                assert fmeta["filtered_category"] == "tile"
                assert fmeta["source_total_records"] == src_tot
                assert fmeta["filtered_records"] == exp_n

                # Verify source manifest on disk remains unmodified and matches recorded source SHA-256
                disk_src_sha = hashlib.sha256(Path(m_rel).read_bytes()).hexdigest()
                assert fmeta["source_manifest_sha256"] == disk_src_sha

    def test_04_extracted_bundle_datamodule_masks_and_tile_augmentation_rules(self, tmp_path: Path) -> None:
        """Extracts bundle to tmp_path and verifies UNetCategoryDataModule, masks, and Tile rules."""
        with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
            zf.extractall(tmp_path)

        dm = UNetCategoryDataModule(
            category="tile",
            dataset_root=tmp_path / "data/raw/mvtec_ad",
            train_manifest_path=tmp_path / "data/splits/protocol_b_supervised_unet/train_manifest.json",
            val_manifest_path=tmp_path / "data/splits/protocol_b_supervised_unet/val_manifest.json",
            batch_size=4,
            num_workers=0,
            seed=42,
        )
        verify_splits_disjoint(dm.train_dataset.records, dm.val_dataset.records)
        assert len(dm.train_dataset) == 243
        assert len(dm.val_dataset) == 52

        # Preserve Tile-specific augmentation rules
        aug = dm.train_dataset.augmentor
        assert aug is not None
        assert aug.allow_vertical_flip is True
        assert aug.allow_rotation_90 is True
        assert aug.config.normalized_input is True
        assert dm.val_dataset.augmentor is None

        # Verify binary masks & image-mask alignment on sample normal and defective validation records
        val_ds = dm.val_dataset
        norm_idx = next(i for i, r in enumerate(val_ds.records) if not r.is_anomalous)
        def_idx = next(i for i, r in enumerate(val_ds.records) if r.is_anomalous)

        norm_item = val_ds[norm_idx]
        def_item = val_ds[def_idx]
        assert norm_item["image"].shape == (3, 256, 256)
        assert norm_item["mask"].shape == (1, 256, 256)
        assert torch.count_nonzero(norm_item["mask"]).item() == 0

        assert def_item["image"].shape == (3, 256, 256)
        assert def_item["mask"].shape == (1, 256, 256)
        assert set(torch.unique(def_item["mask"]).tolist()) == {0.0, 1.0}
        assert torch.count_nonzero(def_item["mask"]).item() > 0

    def test_05_notebook_structure_manual_training_and_isolation(self) -> None:
        """Verifies valid nbformat JSON, Sections A-I, manual-only execution, CUDA guard, and Tile paths."""
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) == 19

        # Every code cell must be unexecuted (manual execution only)
        code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) == 9
        assert all(c["execution_count"] is None and c["outputs"] == [] for c in code_cells)

        md_text = "\n".join("".join(c.get("source", [])) for c in nb["cells"] if c["cell_type"] == "markdown")
        for sec in (
            "Section A", "Section B", "Section C", "Section D", "Section E",
            "Section F", "Section G", "Section H", "Section I",
        ):
            assert sec in md_text, f"Missing {sec} in notebook"

        all_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "VisionInspect_AI/experiments/unet/tile" in all_source
        assert "visioninspect_unet_tile_colab.zip" in all_source
        assert 'category="tile"' in all_source
        assert "if not torch.cuda.is_available():" in all_source
        assert "Silent CPU fallback is prohibited" in all_source
        assert "unet_tile.pt" in all_source
        assert "test_manifest.json" in all_source
        assert "forbidden_test_manifest.exists()" in all_source
        assert "bottle" not in all_source.lower()
        assert "metal_nut" not in all_source.lower()

    def test_06_builder_rejects_missing_checkpoint(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="ResNet18 checkpoint not found"):
            build_colab_tile_bundle(
                project_root=Path("."),
                output_zip=tmp_path / "out.zip",
                checkpoint_path=tmp_path / "missing.pth",
            )
