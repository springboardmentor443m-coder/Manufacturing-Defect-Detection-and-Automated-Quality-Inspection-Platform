"""Unit tests for U-Net model architecture and inference service."""

from pathlib import Path

import pytest

from app.core.config import settings
from app.services.inference_service import ModelNotLoadedError
from app.services.unet_service import (
    UNET_VALIDATED_THRESHOLD,
    clear_unet_cache,
    predict_unet,
)


def test_predict_unet_raises_when_checkpoint_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MODELS_DIR", str(tmp_path / "models"))
    clear_unet_cache()
    dummy_img = tmp_path / "sample.png"
    dummy_img.write_bytes(b"placeholder")

    with pytest.raises(ModelNotLoadedError):
        predict_unet(dummy_img, category="bottle")


def test_unet_architecture_and_inference_with_temp_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    PIL = pytest.importorskip("PIL.Image")

    from app.services.unet_service import UNet

    models_dir = tmp_path / "models" / "bottle"
    models_dir.mkdir(parents=True)
    ckpt_path = models_dir / "unet_bottle.pth"

    model = UNet()
    torch.save(model.state_dict(), ckpt_path)

    img_path = tmp_path / "bottle.png"
    PIL.new("RGB", (300, 300), color=(120, 120, 120)).save(img_path)

    monkeypatch.setattr(settings, "MODELS_DIR", str(tmp_path / "models"))
    clear_unet_cache()

    result = predict_unet(img_path, category="bottle")
    assert result.model_name == "unet"
    assert result.threshold_used == UNET_VALIDATED_THRESHOLD
    assert result.anomaly_map.shape == (256, 256)
    assert result.binary_mask.shape == (256, 256)
    assert set(result.binary_mask.flatten().tolist()).issubset({0, 1})
    assert 0.0 <= result.image_score <= 1.0
    assert result.inference_time_ms >= 0.0
