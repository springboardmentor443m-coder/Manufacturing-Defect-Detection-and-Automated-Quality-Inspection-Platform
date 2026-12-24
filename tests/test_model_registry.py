"""Focused validation tests for Phase 5A verified ModelRegistry.

Covers category handling, Protocol A/B strict isolation, SHA-256 & report
cross-verification, path traversal / symlink containment, determinism, zero-PyTorch
import guarantees, and secret-free error handling without altering real artifacts
or accessing Protocol B test data.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Dict

import pytest
import yaml

from src.core.config import Settings
from src.inference.registry import (
    APPROVED_CATEGORIES,
    ArtifactIntegrityError,
    ArtifactNotFoundError,
    InvalidArtifactPathError,
    ModelRegistry,
    ProtocolConfigurationError,
    UnknownCategoryError,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _create_synthetic_workspace(
    root: Path,
    *,
    include_protocol_a: bool = False,
) -> Dict[str, object]:
    """Builds an isolated synthetic workspace inside tmp_path with valid hashes."""
    models_root = root / "artifacts" / "models"
    reports_root = root / "artifacts" / "reports"
    cfg_dir = root / "configs" / "categories"
    cfg_dir.mkdir(parents=True, exist_ok=True)

    pb_calib_entries: Dict[str, dict] = {}
    pa_calib_entries: Dict[str, dict] = {}

    pc_pb_dir = models_root / "patchcore_protocol_b"
    pc_pa_dir = models_root / "patchcore"
    pc_pb_dir.mkdir(parents=True, exist_ok=True)
    if include_protocol_a:
        pc_pa_dir.mkdir(parents=True, exist_ok=True)

    unet_thresholds = {"bottle": 0.60, "metal_nut": 0.55, "tile": 0.75}

    for idx, cat in enumerate(APPROVED_CATEGORIES):
        pc_pb_bytes = f"synthetic-pc-pb-{cat}-{idx}".encode("utf-8")
        pc_pb_file = pc_pb_dir / f"patchcore_{cat}.pt"
        pc_pb_file.write_bytes(pc_pb_bytes)
        pc_pb_sha = _sha256_bytes(pc_pb_bytes)
        pb_calib_entries[cat] = {
            "category": cat,
            "threshold": 3.5 + idx,
            "model_artifact_sha256": pc_pb_sha,
        }

        pc_pa_sha = None
        if include_protocol_a:
            pc_pa_bytes = f"synthetic-pc-pa-{cat}-{idx}".encode("utf-8")
            pc_pa_file = pc_pa_dir / f"patchcore_{cat}.pt"
            pc_pa_file.write_bytes(pc_pa_bytes)
            pc_pa_sha = _sha256_bytes(pc_pa_bytes)
            pa_calib_entries[cat] = {
                "category": cat,
                "threshold": 3.1 + idx,
                "model_artifact_sha256": pc_pa_sha,
            }

        unet_dir = models_root / "unet" / cat
        unet_dir.mkdir(parents=True, exist_ok=True)
        unet_bytes = f"synthetic-unet-{cat}-{idx}".encode("utf-8")
        unet_file = unet_dir / f"unet_{cat}.pt"
        unet_file.write_bytes(unet_bytes)
        unet_sha = _sha256_bytes(unet_bytes)

        rep_dir = reports_root / "unet" / cat
        rep_dir.mkdir(parents=True, exist_ok=True)
        th = unet_thresholds[cat]
        (rep_dir / "validation_metrics.json").write_text(
            json.dumps(
                {
                    "category": cat,
                    "split_name": "val",
                    "threshold": th,
                    "checkpoint_sha256": unet_sha,
                }
            ),
            encoding="utf-8",
        )
        (rep_dir / "threshold_sweep.json").write_text(
            json.dumps(
                {
                    "category": cat,
                    "split_name": "val",
                    "best_threshold": th,
                    "candidates": [{"threshold": th, "micro_dice": 0.9}],
                }
            ),
            encoding="utf-8",
        )

        pc_cfg: dict = {
            "default_protocol": "protocol_b",
            "backbone": "resnet18",
            "score_space": "unbounded_euclidean_knn_distance",
            "artifact_path": f"artifacts/models/patchcore_protocol_b/patchcore_{cat}.pt",
            "calibration_path": "artifacts/models/patchcore_protocol_b/calibrated_thresholds.json",
            "checkpoint_sha256": pc_pb_sha,
        }
        if include_protocol_a:
            pc_cfg["protocols"] = {
                "protocol_b": {
                    "backbone": "resnet18",
                    "score_space": "unbounded_euclidean_knn_distance",
                    "artifact_path": f"artifacts/models/patchcore_protocol_b/patchcore_{cat}.pt",
                    "calibration_path": "artifacts/models/patchcore_protocol_b/calibrated_thresholds.json",
                    "checkpoint_sha256": pc_pb_sha,
                },
                "protocol_a": {
                    "backbone": "resnet18",
                    "score_space": "unbounded_euclidean_knn_distance",
                    "artifact_path": f"artifacts/models/patchcore/patchcore_{cat}.pt",
                    "calibration_path": "artifacts/models/patchcore/calibrated_thresholds.json",
                    "checkpoint_sha256": pc_pa_sha,
                },
            }

        (cfg_dir / f"{cat}.yaml").write_text(
            yaml.safe_dump(
                {
                    "category": cat,
                    "preprocessing": {
                        "color_space": "RGB",
                        "input_size": {"width": 256, "height": 256},
                        "normalization": {
                            "mean": [0.485, 0.456, 0.406],
                            "std": [0.229, 0.224, 0.225],
                        },
                    },
                    "patchcore": pc_cfg,
                    "unet": {
                        "backbone": "resnet18",
                        "score_space": "sigmoid_pixel_probability",
                        "checkpoint_path": f"artifacts/models/unet/{cat}/unet_{cat}.pt",
                        "validation_metrics_path": f"artifacts/reports/unet/{cat}/validation_metrics.json",
                        "threshold_sweep_path": f"artifacts/reports/unet/{cat}/threshold_sweep.json",
                        "validation_threshold": th,
                        "checkpoint_sha256": unet_sha,
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

    (pc_pb_dir / "calibrated_thresholds.json").write_text(
        json.dumps(
            {
                "dataset_split": "val",
                "protocol": "protocol_b_supervised_unet",
                "category_thresholds": pb_calib_entries,
            }
        ),
        encoding="utf-8",
    )
    if include_protocol_a:
        (pc_pa_dir / "calibrated_thresholds.json").write_text(
            json.dumps(
                {
                    "dataset_split": "val",
                    "protocol": "Protocol A",
                    "categories": pa_calib_entries,
                }
            ),
            encoding="utf-8",
        )

    return {
        "root": root,
        "models_root": models_root,
        "reports_root": reports_root,
        "cfg_dir": cfg_dir,
    }


def test_real_repository_registry_loads_and_verifies_protocol_b() -> None:
    settings = Settings()
    registry = ModelRegistry.from_settings(settings, project_root=REPO_ROOT)

    assert registry.active_protocol == "protocol_b"
    assert registry.list_categories() == ("bottle", "metal_nut", "tile")

    results = registry.verify_all()
    assert set(results.keys()) == {"bottle", "metal_nut", "tile"}

    expected_unet_thresholds = {"bottle": 0.60, "metal_nut": 0.55, "tile": 0.75}
    for cat, res in results.items():
        assert res.verified is True
        assert res.active_protocol == "protocol_b"
        assert res.unet_threshold == pytest.approx(expected_unet_thresholds[cat])
        assert res.patchcore_threshold > 0.0
        manifest = registry.get_artifact_manifest(cat)
        assert manifest.patchcore.verified_sha256 == res.patchcore_sha256
        assert manifest.unet.verified_sha256 == res.unet_sha256
        assert "patchcore_protocol_b" in manifest.patchcore.artifact_path.as_posix()

    # Deterministic repeatability
    results_2 = registry.verify_all()
    assert results_2 == results


def test_category_rejection_and_immutability() -> None:
    registry = ModelRegistry.from_settings(Settings(), project_root=REPO_ROOT)

    for bad_cat in ("gear", "", "   "):
        with pytest.raises(UnknownCategoryError):
            registry.get_category_config(bad_cat)
        with pytest.raises(UnknownCategoryError):
            registry.verify_category(bad_cat)

    cfg = registry.get_category_config("bottle")
    with pytest.raises(AttributeError):
        cfg.category = "tile"  # type: ignore[misc]


def test_protocol_isolation_and_rejection(tmp_path: Path) -> None:
    # Real configs only define Protocol B: requesting Protocol A must fail cleanly without fallback.
    with pytest.raises(ProtocolConfigurationError):
        ModelRegistry.from_settings(
            Settings(PATCHCORE_PROTOCOL="protocol_a"),
            project_root=REPO_ROOT,
        )

    # Unsupported protocol string rejected.
    with pytest.raises(ProtocolConfigurationError):
        ModelRegistry.from_settings(
            Settings(),
            project_root=REPO_ROOT,
            protocol="protocol_z",
        )

    # Explicit synthetic Protocol A block succeeds and isolates from Protocol B.
    env = _create_synthetic_workspace(tmp_path, include_protocol_a=True)
    reg_a = ModelRegistry.from_settings(
        Settings(PATCHCORE_PROTOCOL="protocol_a"),
        project_root=env["root"],  # type: ignore[arg-type]
    )
    res_a = reg_a.verify_all()
    assert reg_a.active_protocol == "protocol_a"
    assert "patchcore_protocol_b" not in reg_a.get_category_config("bottle").patchcore.artifact_path.as_posix()
    assert res_a["bottle"].patchcore_threshold == pytest.approx(3.1)

    # Cross-protocol leakage: YAML for protocol_b pointing to Protocol A folder fails.
    bottle_yaml = Path(env["cfg_dir"]) / "bottle.yaml"  # type: ignore[arg-type]
    data = yaml.safe_load(bottle_yaml.read_text(encoding="utf-8"))
    data["patchcore"]["protocols"]["protocol_b"]["artifact_path"] = "artifacts/models/patchcore/patchcore_bottle.pt"
    bottle_yaml.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ProtocolConfigurationError):
        ModelRegistry.from_settings(
            Settings(PATCHCORE_PROTOCOL="protocol_b"),
            project_root=env["root"],  # type: ignore[arg-type]
        )


def test_integrity_tampering_missing_and_mismatches(tmp_path: Path) -> None:
    env = _create_synthetic_workspace(tmp_path)
    root = Path(env["root"])  # type: ignore[arg-type]

    # 1. Modified artifact bytes fail SHA-256 verification.
    reg = ModelRegistry.from_settings(Settings(), project_root=root)
    pc_file = root / "artifacts" / "models" / "patchcore_protocol_b" / "patchcore_bottle.pt"
    orig_bytes = pc_file.read_bytes()
    pc_file.write_bytes(orig_bytes + b"-tampered")
    with pytest.raises(ArtifactIntegrityError):
        reg.verify_category("bottle")
    pc_file.write_bytes(orig_bytes)

    # 2. Missing artifact raises ArtifactNotFoundError.
    pc_file.unlink()
    with pytest.raises(ArtifactNotFoundError):
        reg.verify_category("bottle")
    pc_file.write_bytes(orig_bytes)

    # 3. Calibration SHA-256 mismatch fails verification.
    calib_file = root / "artifacts" / "models" / "patchcore_protocol_b" / "calibrated_thresholds.json"
    calib_orig = json.loads(calib_file.read_text(encoding="utf-8"))
    calib_bad = json.loads(json.dumps(calib_orig))
    calib_bad["category_thresholds"]["bottle"]["model_artifact_sha256"] = "0" * 64
    calib_file.write_text(json.dumps(calib_bad), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError):
        reg.verify_category("bottle")
    calib_file.write_text(json.dumps(calib_orig), encoding="utf-8")

    # 4. Calibration split 'test' rejected.
    calib_test = json.loads(json.dumps(calib_orig))
    calib_test["dataset_split"] = "test"
    calib_file.write_text(json.dumps(calib_test), encoding="utf-8")
    with pytest.raises(ProtocolConfigurationError):
        reg.verify_category("bottle")
    calib_file.write_text(json.dumps(calib_orig), encoding="utf-8")

    # 5. U-Net checkpoint modification fails SHA-256 verification.
    unet_file = root / "artifacts" / "models" / "unet" / "tile" / "unet_tile.pt"
    unet_orig = unet_file.read_bytes()
    unet_file.write_bytes(unet_orig + b"-corrupt")
    with pytest.raises(ArtifactIntegrityError):
        reg.verify_category("tile")
    unet_file.write_bytes(unet_orig)

    # 6. U-Net threshold mismatch between report & YAML fails verification.
    val_rep = root / "artifacts" / "reports" / "unet" / "metal_nut" / "validation_metrics.json"
    val_orig = json.loads(val_rep.read_text(encoding="utf-8"))
    val_bad = dict(val_orig, threshold=0.99)
    val_rep.write_text(json.dumps(val_bad), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError):
        reg.verify_category("metal_nut")
    val_rep.write_text(json.dumps(val_orig), encoding="utf-8")


def test_path_traversal_absolute_outside_and_symlink_escape_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _create_synthetic_workspace(tmp_path)
    root = Path(env["root"])  # type: ignore[arg-type]
    bottle_yaml = root / "configs" / "categories" / "bottle.yaml"
    base_data = yaml.safe_load(bottle_yaml.read_text(encoding="utf-8"))

    # 1. Parent traversal rejected
    d_trav = yaml.safe_load(yaml.safe_dump(base_data))
    d_trav["patchcore"]["artifact_path"] = "artifacts/models/../../outside.pt"
    bottle_yaml.write_text(yaml.safe_dump(d_trav), encoding="utf-8")
    with pytest.raises(InvalidArtifactPathError):
        ModelRegistry.from_settings(Settings(), project_root=root)

    # 2. Absolute path outside approved root rejected
    outside_file = tmp_path.parent / "outside_model.pt"
    d_abs = yaml.safe_load(yaml.safe_dump(base_data))
    d_abs["unet"]["checkpoint_path"] = str(outside_file.resolve())
    bottle_yaml.write_text(yaml.safe_dump(d_abs), encoding="utf-8")
    with pytest.raises(InvalidArtifactPathError):
        ModelRegistry.from_settings(Settings(), project_root=root)

    # 3. Symlink (or symlink-like resolved target) escaping approved root rejected
    bottle_yaml.write_text(yaml.safe_dump(base_data), encoding="utf-8")
    target_outside = tmp_path / "external_secret.pt"
    target_outside.write_bytes(b"outside")
    link_inside = root / "artifacts" / "models" / "patchcore_protocol_b" / "escaped_link.pt"
    d_sym = yaml.safe_load(yaml.safe_dump(base_data))
    d_sym["patchcore"]["artifact_path"] = "artifacts/models/patchcore_protocol_b/escaped_link.pt"
    bottle_yaml.write_text(yaml.safe_dump(d_sym), encoding="utf-8")

    try:
        os.symlink(target_outside, link_inside)
    except OSError:
        # Windows without Developer Mode / SeCreateSymbolicLinkPrivilege: simulate resolve() pointing outside root
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escaped_link.pt":
                return target_outside.resolve()
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)

    with pytest.raises(InvalidArtifactPathError):
        ModelRegistry.from_settings(Settings(), project_root=root)


def test_registry_no_mkdir_no_torch_and_secret_safe_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Missing category YAML fails clearly
    empty_root = tmp_path / "empty_repo"
    empty_root.mkdir()
    with pytest.raises(ArtifactNotFoundError):
        ModelRegistry.from_settings(Settings(), project_root=empty_root)

    # Initializing with valid repo does not create ARTIFACT_STORE_ROOT
    unused_store = tmp_path / "uncreated_store"
    secret = "TopSecretPgPass987!"
    monkeypatch.setenv("DATABASE_URL", f"postgresql+asyncpg://user:{secret}@localhost:5432/db")
    monkeypatch.setenv("ARTIFACT_STORE_ROOT", str(unused_store))
    settings = Settings()

    reg = ModelRegistry.from_settings(settings, project_root=REPO_ROOT)
    assert not unused_store.exists()

    with pytest.raises(UnknownCategoryError) as exc_info:
        reg.get_category_config("nonexistent_part")
    assert secret not in str(exc_info.value)

    # Subprocess check: registry + verify_all() never imports torch
    code = (
        "import sys; "
        "from src.core.config import Settings; "
        "from src.inference.registry import ModelRegistry; "
        "r = ModelRegistry.from_settings(Settings()); "
        "res = r.verify_all(); "
        "assert all(v.verified for v in res.values()); "
        "assert 'torch' not in sys.modules, 'ModelRegistry must not import torch during verification'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
