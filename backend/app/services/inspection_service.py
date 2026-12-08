
from app.services.patchcore_service import run_patchcore


def run_inspection(image_path: str, category: str) -> dict:
    """
    Run PatchCore anomaly detection.
    U-Net segmentation will remain a separate integration.
    """

    result = run_patchcore(image_path, category)

    return {
        "status": "completed",
        "category": category,
        "decision": "threshold_not_configured",
        "message": (
            "PatchCore inference completed. "
            "Anomaly score generated; decision threshold "
            "must be configured before classifying as normal or defective."
        ),
        "model": result["model"],
        "anomaly_score": result["anomaly_score"],
        "heatmap_path": result["heatmap_path"],
        "segmentation_path": None,
    }
