"""Integration tests for Bottle, Metal Nut, and Tile checkpoints and inference."""

from pathlib import Path
import pytest

from app.core.config import settings
from app.services.image_processing import process_defect_outputs
from app.services.inference_service import ModelNotLoadedError, predict
from app.services.patchcore_service import clear_patchcore_cache
from app.services.quality_rules import evaluate_quality_decision
from app.services.unet_service import WideUNet, clear_unet_cache, predict_unet, preprocess_for_unet


def test_wide_unet_architecture_and_threshold_from_temp_checkpoint(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    PIL = pytest.importorskip("PIL.Image")

    models_dir = tmp_path / "models" / "metal_nut"
    models_dir.mkdir(parents=True)
    ckpt_path = models_dir / "unet_metal_nut.pth"

    model = WideUNet()
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "image_size": 256,
            "category": "metal_nut",
            "threshold": 0.5,
        },
        ckpt_path,
    )

    img_path = tmp_path / "nut.png"
    PIL.new("RGB", (300, 300), color=(110, 110, 110)).save(img_path)

    monkeypatch.setattr(settings, "MODELS_DIR", str(tmp_path / "models"))
    clear_unet_cache()

    result = predict_unet(img_path, category="metal_nut")
    assert result.model_name == "unet"
    assert result.model_version == "metal_nut-unet-v1"
    assert result.threshold_used == 0.50164753
    assert result.pixel_threshold_used == 0.20414446
    assert result.anomaly_map.shape == (256, 256)
    assert result.binary_mask.shape == (256, 256)


@pytest.mark.parametrize("category", ["bottle", "metal_nut", "tile"])
def test_real_checkpoints_load_and_run_cpu_inference(category, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    PIL = pytest.importorskip("PIL.Image")

    models_root = Path(settings.MODELS_DIR)
    pc_ckpt = models_root / category / f"patchcore_{category}.pth"
    un_ckpt = models_root / category / f"unet_{category}.pth"
    if not (pc_ckpt.exists() and un_ckpt.exists()):
        pytest.skip(f"Local checkpoints for '{category}' not present.")

    monkeypatch.setattr(settings, "RESULTS_DIR", str(tmp_path / "results"))
    clear_patchcore_cache()
    clear_unet_cache()

    img_path = tmp_path / f"{category}_sample.png"
    PIL.new("RGB", (256, 256), color=(128, 128, 128)).save(img_path)

    pc_res = predict(img_path, category=category, model_name="patchcore")
    assert pc_res.model_name == "patchcore"
    assert pc_res.anomaly_map.shape == (256, 256)
    assert pc_res.binary_mask.shape == (256, 256)
    assert pc_res.threshold_used > 0
    assert pc_res.pixel_threshold_used > 0

    pc_proc = process_defect_outputs(f"test_pc_{category}", img_path, pc_res.anomaly_map, pc_res.binary_mask)
    assert pc_proc.mask_path.exists()
    assert pc_proc.heatmap_path.exists()
    assert pc_proc.overlay_path.exists()

    pc_qc = evaluate_quality_decision(
        category=category,
        model_name="patchcore",
        anomaly_score=pc_res.image_score,
        threshold=pc_res.threshold_used,
        defect_area_px=pc_proc.defect_area_px,
        defect_area_pct=pc_proc.defect_area_pct,
        region_count=pc_proc.region_count,
    )
    assert "Unsupported category" not in pc_qc.reason

    un_res = predict(img_path, category=category, model_name="unet")
    assert un_res.model_name == "unet"
    assert un_res.anomaly_map.shape == (256, 256)
    assert un_res.binary_mask.shape == (256, 256)
    assert 0.0 <= un_res.image_score <= 1.0
    expected_unet_thresholds = {
        "bottle": (0.85, 0.85),
        "metal_nut": (0.50164753, 0.20414446),
        "tile": (0.68409260, 0.25755405),
    }[category]
    assert (un_res.threshold_used, un_res.pixel_threshold_used) == expected_unet_thresholds

    un_proc = process_defect_outputs(f"test_un_{category}", img_path, un_res.anomaly_map, un_res.binary_mask)
    assert un_proc.mask_path.exists()
    assert un_proc.heatmap_path.exists()
    assert un_proc.overlay_path.exists()


def test_missing_checkpoint_error_for_new_categories(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MODELS_DIR", str(tmp_path / "empty_models"))
    clear_patchcore_cache()
    clear_unet_cache()
    dummy = tmp_path / "img.png"
    dummy.write_bytes(b"placeholder")

    for cat in ("metal_nut", "tile"):
        for model_name in ("patchcore", "unet"):
            with pytest.raises(ModelNotLoadedError):
                predict(dummy, category=cat, model_name=model_name)


def test_unet_preprocessing_matches_training_notebooks(tmp_path):
    torch = pytest.importorskip("torch")
    transforms = pytest.importorskip("torchvision.transforms")
    PIL = pytest.importorskip("PIL.Image")

    img_path = tmp_path / "tile_check.png"
    img = PIL.new("RGB", (300, 300), color=(140, 120, 100))
    img.save(img_path)

    # Bottle: [0, 1] without ImageNet normalization
    t_bottle = preprocess_for_unet(img_path, image_size=256, normalize_imagenet=False)
    assert t_bottle.shape == (1, 3, 256, 256)
    assert 0.0 <= float(t_bottle.min()) and float(t_bottle.max()) <= 1.0

    # Tile / Metal Nut: exact match with torchvision Resize + ToTensor + ImageNet Normalize
    t_tile = preprocess_for_unet(img_path, image_size=256, normalize_imagenet=True)
    nb_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    expected = nb_transform(img).unsqueeze(0)
    assert torch.allclose(t_tile, expected, atol=1e-5)
