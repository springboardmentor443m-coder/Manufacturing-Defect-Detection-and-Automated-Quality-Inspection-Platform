
from pathlib import Path

from src.inference.pipeline import InspectionPipeline

# Initialize both trained models
pipeline = InspectionPipeline()

# Select one bottle test image
image_path = Path(
    "data/mvtec_anomaly_detection/bottle/test/broken_small/000.png"
)

if not image_path.exists():
    raise FileNotFoundError(
        f"Test image not found: {image_path}"
    )

# Run inspection
result = pipeline.inspect(image_path)

print("\n========== INSPECTION RESULTS ==========")

print("\nU-NET")
print("Defect area:", result["unet"]["defect_area_pixels"])
print("Defect ratio:", result["unet"]["defect_area_ratio"])
print("Mask shape:", result["unet"]["mask"].shape)

print("\nPATCHCORE")
print("Anomaly score:", result["patchcore"]["anomaly_score"])
print("Defect area:", result["patchcore"]["defect_area_pixels"])
print("Defect ratio:", result["patchcore"]["defect_area_ratio"])
print("Mask shape:", result["patchcore"]["mask"].shape)

print("\nSUCCESS: Both models completed inference!")