
from pathlib import Path
from src.inference.pipeline import InspectionPipeline

pipeline = InspectionPipeline()

test_images = {
    "Normal bottle": "data/mvtec_anomaly_detection/bottle/test/good/000.png",
    "Broken large bottle": "data/mvtec_anomaly_detection/bottle/test/broken_large/000.png"
}

for label, image_path in test_images.items():
    if not Path(image_path).exists():
        print(f"\nImage not found: {image_path}")
        continue

    result = pipeline.inspect(image_path)

    print("\n" + "=" * 45)
    print(label)
    print("=" * 45)
    print("U-Net defect area:", f'{result["unet"]["defect_area_ratio"]:.2%}')
    print("PatchCore defect area:", f'{result["patchcore"]["defect_area_ratio"]:.2%}')
    print("PatchCore anomaly score:", result["patchcore"]["anomaly_score"])
    print("QC decision:", result["qc"]["decision"])
    print("Reason:", result["qc"]["reasons"])