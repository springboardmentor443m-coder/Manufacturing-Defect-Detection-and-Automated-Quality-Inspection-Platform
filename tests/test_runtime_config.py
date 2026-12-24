"""Focused validation tests for Phase 5A.2 centralized runtime configuration.

Verifies Pydantic Settings defaults/overrides/validation, secret masking, absence of
filesystem or ML-loading side effects, and verified category YAML metadata without
loading PyTorch checkpoints or touching Protocol B test data.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from src.core.config import Settings, get_settings
from src.preprocessing.preprocessor import ImagePreprocessConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
CATEGORIES_DIR = REPO_ROOT / "configs" / "categories"
CATEGORIES = ("bottle", "metal_nut", "tile")


def _sha256_file(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def test_settings_defaults_and_no_directory_creation(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for key in (
        "APP_NAME",
        "APP_ENV",
        "DEBUG",
        "ML_DEVICE",
        "PATCHCORE_PROTOCOL",
        "ARTIFACT_STORE_ROOT",
        "MODEL_ARTIFACT_ROOT",
        "INFERENCE_TIMEOUT_SEC",
        "MAX_UPLOAD_SIZE_MB",
        "DATABASE_URL",
        "LOG_LEVEL",
    ):
        monkeypatch.delenv(key, raising=False)

    settings = Settings()
    assert settings.APP_NAME == "VisionInspect AI"
    assert settings.APP_ENV == "development"
    assert settings.DEBUG is False
    assert settings.ML_DEVICE == "cpu"
    assert settings.PATCHCORE_PROTOCOL == "protocol_b"
    assert settings.ARTIFACT_STORE_ROOT == Path("artifacts/inspections")
    assert settings.MODEL_ARTIFACT_ROOT == Path("artifacts/models")
    assert settings.INFERENCE_TIMEOUT_SEC == 5.0
    assert settings.MAX_UPLOAD_SIZE_MB == 15
    assert settings.max_upload_size_bytes == 15 * 1024 * 1024
    assert settings.DATABASE_URL is None
    assert settings.LOG_LEVEL == "INFO"

    # Settings construction must not create uninitialized directories on disk.
    unused_store = tmp_path / "should_not_exist"
    monkeypatch.setenv("ARTIFACT_STORE_ROOT", str(unused_store))
    s2 = Settings()
    assert s2.ARTIFACT_STORE_ROOT == unused_store
    assert not unused_store.exists()

    get_settings.cache_clear()
    assert isinstance(get_settings(), Settings)
    get_settings.cache_clear()


def test_settings_env_overrides_and_secret_masking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APP_NAME", "VisionInspect QA")
    monkeypatch.setenv("APP_ENV", "Staging")
    monkeypatch.setenv("DEBUG", "true")
    monkeypatch.setenv("ML_DEVICE", "CUDA:0")
    monkeypatch.setenv("PATCHCORE_PROTOCOL", "protocol_a")
    monkeypatch.setenv("INFERENCE_TIMEOUT_SEC", "12.5")
    monkeypatch.setenv("MAX_UPLOAD_SIZE_MB", "20")
    monkeypatch.setenv("LOG_LEVEL", "warning")
    secret_dsn = "postgresql+asyncpg://operator:supersecret_pass@db:5432/visioninspect"
    monkeypatch.setenv("DATABASE_URL", secret_dsn)

    settings = Settings()
    assert settings.APP_NAME == "VisionInspect QA"
    assert settings.APP_ENV == "staging"
    assert settings.DEBUG is True
    assert settings.ML_DEVICE == "cuda:0"
    assert settings.PATCHCORE_PROTOCOL == "protocol_a"
    assert settings.INFERENCE_TIMEOUT_SEC == 12.5
    assert settings.MAX_UPLOAD_SIZE_MB == 20
    assert settings.LOG_LEVEL == "WARNING"
    assert settings.DATABASE_URL is not None
    assert settings.DATABASE_URL.get_secret_value() == secret_dsn

    # Secret must never leak via repr, str, or safe_model_dump.
    assert "supersecret_pass" not in repr(settings)
    assert "supersecret_pass" not in str(settings)
    safe = settings.safe_model_dump()
    assert safe["DATABASE_URL"] == "***"
    assert "supersecret_pass" not in str(safe)


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        ("ML_DEVICE", "tpu"),
        ("ML_DEVICE", "gpu"),
        ("ML_DEVICE", ""),
        ("ML_DEVICE", "cuda:abc"),
        ("PATCHCORE_PROTOCOL", "protocol_c"),
        ("PATCHCORE_PROTOCOL", ""),
        ("APP_ENV", "local"),
        ("LOG_LEVEL", "VERBOSE"),
        ("INFERENCE_TIMEOUT_SEC", "0"),
        ("INFERENCE_TIMEOUT_SEC", "-5"),
        ("INFERENCE_TIMEOUT_SEC", "nan"),
        ("MAX_UPLOAD_SIZE_MB", "0"),
        ("APP_NAME", "   "),
    ],
)
def test_settings_invalid_values_raise_validation_error(
    monkeypatch: pytest.MonkeyPatch, env_key: str, env_val: str
) -> None:
    monkeypatch.setenv(env_key, env_val)
    with pytest.raises(ValidationError):
        Settings()


def test_config_module_does_not_import_torch() -> None:
    code = (
        "import sys; "
        "from src.core.config import Settings; "
        "s = Settings(); "
        "assert 'torch' not in sys.modules, 'src.core.config must not import torch'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize("category", CATEGORIES)
def test_category_yaml_integrity_and_artifact_verification(category: str) -> None:
    yaml_path = CATEGORIES_DIR / f"{category}.yaml"
    assert yaml_path.is_file(), f"Missing category config: {yaml_path}"

    raw_text = yaml_path.read_text(encoding="utf-8")
    assert "password" not in raw_text.lower()
    assert "secret" not in raw_text.lower()

    data = yaml.safe_load(raw_text)
    assert isinstance(data, dict)
    assert data["category"] == category

    # Preprocessing matches src/preprocessing/preprocessor.py defaults
    pre = data["preprocessing"]
    defaults = ImagePreprocessConfig()
    assert pre["color_space"] == "RGB"
    assert (pre["input_size"]["width"], pre["input_size"]["height"]) == defaults.target_size
    assert tuple(pre["normalization"]["mean"]) == pytest.approx(defaults.mean)
    assert tuple(pre["normalization"]["std"]) == pytest.approx(defaults.std)

    # PatchCore Protocol B checks (no Protocol A paths, separate score space)
    pc = data["patchcore"]
    assert pc["default_protocol"] == "protocol_b"
    assert pc["backbone"] == "resnet18"
    assert pc["score_space"] == "unbounded_euclidean_knn_distance"
    assert "artifacts/models/patchcore/" not in pc["artifact_path"]

    pc_artifact = REPO_ROOT / pc["artifact_path"]
    pc_calib = REPO_ROOT / pc["calibration_path"]
    assert pc_artifact.is_file()
    assert pc_calib.is_file()
    assert _sha256_file(pc_artifact) == pc["checkpoint_sha256"]

    calib_json = json.loads(pc_calib.read_text(encoding="utf-8"))
    assert calib_json["category_thresholds"][category]["model_artifact_sha256"] == pc["checkpoint_sha256"]

    # U-Net artifact & threshold checks (no torch.load)
    unet = data["unet"]
    assert unet["backbone"] == "resnet18"
    assert unet["score_space"] == "sigmoid_pixel_probability"

    unet_ckpt = REPO_ROOT / unet["checkpoint_path"]
    unet_val = REPO_ROOT / unet["validation_metrics_path"]
    assert unet_ckpt.is_file()
    assert unet_val.is_file()
    assert _sha256_file(unet_ckpt) == unet["checkpoint_sha256"]

    val_json = json.loads(unet_val.read_text(encoding="utf-8"))
    assert val_json["category"] == category
    assert float(unet["validation_threshold"]) == pytest.approx(float(val_json["threshold"]))
    assert val_json["checkpoint_sha256"] == unet["checkpoint_sha256"]
