"""Unit tests for PatchCore feature extractor and inference service."""

import pytest

from app.core.config import settings
from app.services.inference_service import ModelNotLoadedError
from app.services.patchcore_service import (
    PATCHCORE_DEFAULT_IMAGE_THRESHOLD,
    PATCHCORE_DEFAULT_PIXEL_THRESHOLD,
    clear_patchcore_cache,
    predict_patchcore,
)


def test_predict_patchcore_raises_when_checkpoint_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MODELS_DIR", str(tmp_path / "models"))
    clear_patchcore_cache()
    dummy_img = tmp_path / "sample.png"
    dummy_img.write_bytes(b"placeholder")

    with pytest.raises(ModelNotLoadedError):
        predict_patchcore(dummy_img, category="bottle")


def test_patchcore_inference_with_temp_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    torchvision = pytest.importorskip("torchvision")
    PIL = pytest.importorskip("PIL.Image")

    from app.services.patchcore_service import FeatureExtractor

    models_dir = tmp_path / "models" / "bottle"
    models_dir.mkdir(parents=True)
    ckpt_path = models_dir / "patchcore_bottle.pth"

    backbone = torchvision.models.resnet18(weights=None)
    extractor = FeatureExtractor(backbone)
    memory_bank = torch.randn(64, 384)
    memory_bank = torch.nn.functional.normalize(memory_bank, p=2, dim=-1)

    torch.save(
        {
            "backbone": extractor.state_dict(),
            "memory_bank": memory_bank,
            "image_threshold": PATCHCORE_DEFAULT_IMAGE_THRESHOLD,
            "pixel_threshold": PATCHCORE_DEFAULT_PIXEL_THRESHOLD,
            "image_size": 256,
        },
        ckpt_path,
    )

    img_path = tmp_path / "bottle.png"
    PIL.new("RGB", (300, 300), color=(140, 140, 140)).save(img_path)

    monkeypatch.setattr(settings, "MODELS_DIR", str(tmp_path / "models"))
    clear_patchcore_cache()

    result = predict_patchcore(img_path, category="bottle")
    assert result.model_name == "patchcore"
    assert result.threshold_used == PATCHCORE_DEFAULT_IMAGE_THRESHOLD
    assert result.pixel_threshold_used == PATCHCORE_DEFAULT_PIXEL_THRESHOLD
    assert result.anomaly_map.shape == (256, 256)
    assert result.binary_mask.shape == (256, 256)
    assert set(result.binary_mask.flatten().tolist()).issubset({0, 1})
    assert result.image_score >= 0.0
    assert result.inference_time_ms >= 0.0
