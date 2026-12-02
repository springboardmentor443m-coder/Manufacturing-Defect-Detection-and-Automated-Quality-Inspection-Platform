
import os
import cv2
import numpy as np
import joblib
from skimage.feature import hog


# --------------------------------------------------
# 1. PROJECT DIRECTORY CONFIGURATION
# --------------------------------------------------

# prediction.py is inside:
# backend/app/services/

# Go three levels up to reach VisionInspect_AI/
BASE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "..")
)

MODELS_DIR = os.path.join(BASE_DIR, "models")


# --------------------------------------------------
# 2. HOG FEATURE EXTRACTION
# --------------------------------------------------

def extract_hog_features(image_path):
    """
    Read an image, preprocess it, and extract HOG features.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(
            f"Unable to read image: {image_path}"
        )

    image = cv2.resize(image, (128, 128))

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    features = hog(
        gray,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    return features


# --------------------------------------------------
# 3. DEFECT PREDICTION
# --------------------------------------------------

def predict_defect(image_path, product):
    """
    Predict whether a Bottle or Cable image is
    Normal or Defective.
    """

    product = product.lower()

    if product not in ["bottle", "cable"]:
        raise ValueError(
            "Product must be 'bottle' or 'cable'."
        )

    # Extract HOG features
    features = extract_hog_features(image_path)

    features = features.reshape(1, -1)

    # ----------------------------------------------
    # BOTTLE: CALIBRATED ISOLATION FOREST
    # ----------------------------------------------

    if product == "bottle":

        model_path = os.path.join(
            MODELS_DIR,
            "bottle_isolation_forest.pkl"
        )

        threshold_path = os.path.join(
            MODELS_DIR,
            "bottle_isolation_forest_threshold.npy"
        )

        model = joblib.load(model_path)

        threshold = float(
            np.load(threshold_path)
        )

        anomaly_score = model.score_samples(features)

        prediction = int(
            anomaly_score[0] < threshold
        )

    # ----------------------------------------------
    # CABLE: ONE-CLASS SVM
    # ----------------------------------------------

    else:

        model_path = os.path.join(
            MODELS_DIR,
            "cable_one_class_svm.pkl"
        )

        model = joblib.load(model_path)

        anomaly_score = model.decision_function(
            features
        )

        raw_prediction = model.predict(features)[0]

        prediction = (
            1 if raw_prediction == -1 else 0
        )

    # ----------------------------------------------
    # 4. RETURN PREDICTION RESULT
    # ----------------------------------------------

    result = {
        "product": product.capitalize(),
        "prediction": (
            "Defective" if prediction == 1 else "Normal"
        ),
        "prediction_label": prediction,
        "anomaly_score": float(anomaly_score[0])
    }

    return result
