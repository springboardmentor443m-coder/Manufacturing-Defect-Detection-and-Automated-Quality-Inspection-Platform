import cv2
import numpy as np


def preprocess_image(image_path: str):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Unable to read image")

    resized = cv2.resize(image, (224, 224))

    denoised = cv2.GaussianBlur(resized, (3, 3), 0)

    return denoised

def validate_image_quality(image_path: str):
    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Invalid or unreadable image")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    brightness = float(np.mean(gray))
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    issues = []

    if brightness < 40:
        issues.append("Image is too dark")
    elif brightness > 220:
        issues.append("Image is too bright")

    if sharpness < 50:
        issues.append("Image may be blurry")

    return {
        "brightness": round(brightness, 2),
        "sharpness": round(sharpness, 2),
        "quality": "Good" if not issues else "Needs Review",
        "issues": issues
    }