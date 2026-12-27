"""Model metadata, experimental benchmarks, and artifact availability routes."""

from fastapi import APIRouter

from app.schemas.inspection import (
    CategoryModelDetail,
    ModelExperimentalMetrics,
    ModelInfoItem,
    ModelsResponse,
)
from app.services.inference_service import get_expected_checkpoint_path

router = APIRouter(prefix="/models", tags=["models"])

CATEGORY_CONFIG = {
    "bottle": {
        "display_name": "Bottle",
        "known_defect_types": ["broken_large", "broken_small", "contamination"],
        "patchcore_thresholds": {
            "image_threshold": 0.63421506,
            "pixel_threshold": 0.44552332,
            "image_size": 256,
        },
        "unet_thresholds": {
            "pixel_threshold": 0.85,
            "image_size": 256,
        },
    },
    "metal_nut": {
        "display_name": "Metal Nut",
        "known_defect_types": ["bent", "color", "flip", "scratch"],
        "patchcore_thresholds": {
            "image_threshold": 0.83518714,
            "pixel_threshold": 0.71648157,
            "image_size": 256,
        },
        "unet_thresholds": {
            "image_threshold": 0.50164753,
            "pixel_threshold": 0.20414446,
            "image_size": 256,
        },
    },
    "tile": {
        "display_name": "Tile",
        "known_defect_types": ["crack", "glue_strip", "gray_stroke", "oil", "rough"],
        "patchcore_thresholds": {
            "image_threshold": 0.92241663,
            "pixel_threshold": 0.70139134,
            "image_size": 256,
        },
        "unet_thresholds": {
            "image_threshold": 0.68409260,
            "pixel_threshold": 0.25755405,
            "image_size": 256,
        },
    },
}


def _build_category_details(model_id: str) -> dict[str, CategoryModelDetail]:
    thresh_key = "patchcore_thresholds" if model_id == "patchcore" else "unet_thresholds"
    details: dict[str, CategoryModelDetail] = {}
    for cat_id, cfg in CATEGORY_CONFIG.items():
        ckpt_path = get_expected_checkpoint_path(cat_id, model_id)
        details[cat_id] = CategoryModelDetail(
            display_name=cfg["display_name"],
            artifact_available=ckpt_path.exists(),
            expected_artifact_path=str(ckpt_path),
            validated_thresholds=cfg[thresh_key],
            known_defect_types=cfg["known_defect_types"],
        )
    return details


@router.get("", response_model=ModelsResponse)
def get_models_info() -> ModelsResponse:
    """Return supported categories, model versions, artifact status, and experimental metrics."""
    supported = list(CATEGORY_CONFIG.keys())
    patchcore_details = _build_category_details("patchcore")
    unet_details = _build_category_details("unet")

    models = [
        ModelInfoItem(
            id="patchcore",
            name="PatchCore",
            version="bottle-resnet18-v1",
            architecture="ResNet18 (layer2 + layer3) + Coreset Memory Bank (3000 x 384)",
            paradigm="Normal-only anomaly detection",
            description=(
                "Extracts multi-scale L2-normalized patch embeddings from normal product images "
                "and scores test patches by nearest-neighbor distance to the category memory bank."
            ),
            supported_categories=supported,
            artifact_available=patchcore_details["bottle"].artifact_available,
            expected_artifact_path=patchcore_details["bottle"].expected_artifact_path,
            validated_thresholds=patchcore_details["bottle"].validated_thresholds,
            category_details=patchcore_details,
            experimental_metrics=ModelExperimentalMetrics(
                image_auroc=0.9958,
                pixel_auroc=0.9872,
                mean_dice=0.5814,
                image_recall=1.0000,
                image_fpr=0.0500,
                normal_pixel_fpr=0.0041,
                image_accuracy=0.9688,
            ),
            limitations=[
                "Experimental benchmark metrics above were measured on a custom 32-image MVTec AD bottle test split; not a production guarantee.",
                "Not validated as a safety-critical industrial inspection system.",
                "Anomaly scores are uncalibrated nearest-neighbor feature distances, not defect probabilities.",
            ],
        ),
        ModelInfoItem(
            id="unet",
            name="U-Net",
            version="bottle-unet-v1",
            architecture="4-stage U-Net (Bottle: 32-512 ch; Metal Nut & Tile: 64-1024 ch)",
            paradigm="Supervised defect segmentation",
            description=(
                "Predicts pixel-level defect logits from 256x256 RGB images; "
                "applies sigmoid activation and a category-specific checkpoint threshold."
            ),
            supported_categories=supported,
            artifact_available=unet_details["bottle"].artifact_available,
            expected_artifact_path=unet_details["bottle"].expected_artifact_path,
            validated_thresholds=unet_details["bottle"].validated_thresholds,
            category_details=unet_details,
            experimental_metrics=ModelExperimentalMetrics(
                image_auroc=0.9167,
                pixel_auroc=0.9201,
                mean_dice=0.5649,
                image_recall=1.0000,
                image_fpr=0.8500,
                normal_pixel_fpr=0.0110,
            ),
            limitations=[
                "High image-level false-positive rate (0.8500 on the bottle custom test split); not suitable as a standalone image classifier.",
                "Experimental benchmark metrics above were measured on a custom MVTec AD bottle test split; not a production guarantee.",
                "Not validated as a safety-critical industrial inspection system.",
            ],
        ),
    ]

    return ModelsResponse(
        supported_categories=supported,
        models=models,
        disclaimer=(
            "VisionInspect AI is an academic research prototype based on the MVTec AD dataset "
            "(bottle, metal_nut, tile). Recorded benchmark metrics reflect the bottle custom test split only and are not production performance guarantees."
        ),
    )
