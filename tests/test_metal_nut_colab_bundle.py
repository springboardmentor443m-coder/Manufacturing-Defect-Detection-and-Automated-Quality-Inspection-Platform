"""Focused tests for Phase 4D.4 Metal Nut U-Net Colab bundle, derived manifests, and notebook."""

from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import pytest

from scripts.prepare_colab_metal_nut_bundle import (
    RESNET18_EXPECTED_SHA256,
    build_colab_metal_nut_bundle,
    verify_archive_path_safe,
)
from src.models.unet import UNetCategoryDataModule, verify_splits_disjoint


BUNDLE_ZIP = Path("colab_bundle/visioninspect_unet_metal_nut_colab.zip")
NOTEBOOK_PATH = Path("notebooks/unet/colab_metal_nut_training.ipynb")
GUIDE_PATH = Path("notebooks/unet/COLAB_METAL_NUT_TRAINING_GUIDE.md")


class TestMetalNutColabBundle:
    """Integrity, category isolation, and test-data firewall checks for Metal Nut Colab setup."""

    def test_01_bundle_and_notebook_files_exist(self) -> None:
        assert BUNDLE_ZIP.is_file(), f"Missing Metal Nut bundle ZIP: {BUNDLE_ZIP}"
        assert NOTEBOOK_PATH.is_file(), f"Missing Metal Nut notebook: {NOTEBOOK_PATH}"
        assert GUIDE_PATH.is_file(), f"Missing Metal Nut guide: {GUIDE_PATH}"

    def test_02_strict_path_and_name_exclusions(self) -> None:
        """Verifies zero test_manifest, bottle, tile, patchcore, .env, .git, or secrets in ZIP."""
        forbidden_tokens = (
            ".git",
            ".env",
            "__pycache__",
            ".pytest_cache",
            "patchcore",
            "test_manifest",
            "bottle",
            "tile",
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

        # Direct unit check of path guard
        with pytest.raises(ValueError, match="Security/isolation violation"):
            verify_archive_path_safe("data/splits/protocol_b_supervised_unet/test_manifest.json")
        with pytest.raises(ValueError, match="Security/isolation violation"):
            verify_archive_path_safe("data/raw/mvtec_ad/bottle/train/good/000.png")

    def test_03_bundle_manifest_checksums_and_derived_manifests(self) -> None:
        """Verifies all SHA-256 checksums, asset counts, and metal_nut-only derived manifests."""
        with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
            names = set(zf.namelist())
            assert "bundle_manifest.json" in names
            bm = json.loads(zf.read("bundle_manifest.json").decode("utf-8"))

            assert bm["category"] == "metal_nut"
            assert bm["protocol"] == "protocol_b_supervised_unet"
            assert bm["resnet18_checkpoint_sha256"] == RESNET18_EXPECTED_SHA256
            assert bm["asset_counts"] == {
                "train_images": 234,
                "train_masks": 65,
                "val_images": 49,
                "val_masks": 13,
            }
            assert len(bm["files"]) + 1 == len(names)

            # Verify every archived file's byte size and SHA-256
            for entry in bm["files"]:
                raw = zf.read(entry["path"])
                assert len(raw) == entry["size_bytes"]
                assert hashlib.sha256(raw).hexdigest() == entry["sha256"]

            # Verify derived manifests contain ONLY metal_nut records + source hash provenance
            for sp, exp_n, src_tot in [("train", 234, 681), ("val", 49, 144)]:
                m_rel = f"data/splits/protocol_b_supervised_unet/{sp}_manifest.json"
                m_data = json.loads(zf.read(m_rel).decode("utf-8"))
                assert m_data["split_name"] == sp
                assert m_data["total_records"] == exp_n
                assert len(m_data["records"]) == exp_n
                assert all(r["category"] == "metal_nut" for r in m_data["records"])
                fmeta = m_data["filtering_metadata"]
                assert fmeta["derived_manifest"] is True
                assert fmeta["filtered_category"] == "metal_nut"
                assert fmeta["source_total_records"] == src_tot
                assert fmeta["filtered_records"] == exp_n

                # Verify source manifest on disk remains unmodified and matches recorded source SHA-256
                disk_src_sha = hashlib.sha256(Path(m_rel).read_bytes()).hexdigest()
                assert fmeta["source_manifest_sha256"] == disk_src_sha

    def test_04_extracted_bundle_datamodule_and_augmentation_rules(self, tmp_path: Path) -> None:
        """Extracts bundle to tmp_path and verifies UNetCategoryDataModule + Metal Nut rules (zero training)."""
        with zipfile.ZipFile(BUNDLE_ZIP, "r") as zf:
            zf.extractall(tmp_path)

        dm = UNetCategoryDataModule(
            category="metal_nut",
            dataset_root=tmp_path / "data/raw/mvtec_ad",
            train_manifest_path=tmp_path / "data/splits/protocol_b_supervised_unet/train_manifest.json",
            val_manifest_path=tmp_path / "data/splits/protocol_b_supervised_unet/val_manifest.json",
            batch_size=4,
            num_workers=0,
            seed=42,
        )
        verify_splits_disjoint(dm.train_dataset.records, dm.val_dataset.records)
        assert len(dm.train_dataset) == 234
        assert len(dm.val_dataset) == 49
        assert dm.train_dataset.augmentor is not None
        assert dm.train_dataset.augmentor.allow_vertical_flip is True
        assert dm.train_dataset.augmentor.allow_rotation_90 is True
        assert dm.val_dataset.augmentor is None

    def test_05_notebook_schema_cuda_guard_and_drive_output_paths(self) -> None:
        """Verifies valid nbformat JSON, strict CUDA requirement, and Metal Nut Drive paths."""
        nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        assert nb["nbformat"] == 4
        assert len(nb["cells"]) >= 18

        all_source = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
        assert "VisionInspect_AI/experiments/unet/metal_nut" in all_source
        assert "visioninspect_unet_metal_nut_colab.zip" in all_source
        assert 'category="metal_nut"' in all_source
        assert "if not torch.cuda.is_available():" in all_source
        assert "Silent CPU fallback is prohibited" in all_source
        assert "unet_metal_nut.pt" in all_source
        assert "test_manifest.json" in all_source  # present ONLY in explicit absence-enforcement check
        assert "forbidden_test_manifest.exists()" in all_source
        assert "bottle" not in all_source.lower().replace("independent from bottle; bottle and tile excluded", "")

    def test_06_builder_rejects_missing_checkpoint(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="ResNet18 checkpoint not found"):
            build_colab_metal_nut_bundle(
                project_root=Path("."),
                output_zip=tmp_path / "out.zip",
                checkpoint_path=tmp_path / "missing.pth",
            )
