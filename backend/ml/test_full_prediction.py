
import os
from PIL import Image

from backend.predictor import predict_anomaly


# Change this path to an existing test image
IMAGE_PATH = r"C:\Users\tuvis\Downloads\archive (6)\bottle\test\broken_large\000.png"

PRODUCT = "bottle"


image = Image.open(IMAGE_PATH)

result = predict_anomaly(image, PRODUCT)

print("\n========== VISIONINSPECT AI RESULTS ==========")

print("Product:", result["product"])
print("Prediction:", result["prediction"])

print("Anomaly Score:", result["anomaly_score"])
print("Threshold:", result["threshold"])

print("Defect Type:", result["defect_type"])
print(
    "Classification Confidence:",
    result["classification_confidence"], "%"
)

print(
    "Defect Area:",
    result["defect_area_percentage"], "%"
)

print(
    "Segmentation Mask Shape:",
    len(result["segmentation_mask"]),
    "x",
    len(result["segmentation_mask"][0])
)

print("==============================================")
