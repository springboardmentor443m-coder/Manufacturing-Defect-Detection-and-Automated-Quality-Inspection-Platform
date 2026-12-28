
import torch
import torch.nn.functional as F
import numpy as np

from PIL import Image
from torchvision import transforms

from backend.model_loader import (
    feature_extractor,
    memory_banks,
    thresholds,
    unet_model,
    defect_classifier,
    PRODUCT_CLASS_INDICES,
    CLASS_NAMES,
    PRODUCTS,
    DEVICE
)


# ======================================
# IMAGE PREPROCESSING
# ======================================

# PatchCore preprocessing: 224 x 224
patchcore_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# U-Net preprocessing: 256 x 256
unet_transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# Defect classifier preprocessing: 224 x 224
classifier_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ======================================
# MAIN PREDICTION FUNCTION
# ======================================

def predict_anomaly(image: Image.Image, product: str):

    if product not in PRODUCTS:
        raise ValueError("Unsupported product category")

    image = image.convert("RGB")

    # ======================================
    # 1. PATCHCORE ANOMALY DETECTION
    # ======================================

    image_tensor = (
        patchcore_transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        feature_map = feature_extractor(image_tensor)

        patches = feature_map.squeeze(0).permute(1, 2, 0)
        patches = patches.reshape(-1, 384)

        patches = F.normalize(patches, p=2, dim=1)

        distances = torch.cdist(
            patches.cpu(),
            memory_banks[product]
        )

        nearest_distances = distances.min(dim=1).values

        anomaly_score = nearest_distances.max().item()

        anomaly_map = nearest_distances.reshape(28, 28).numpy()

    threshold = thresholds[product]

    prediction = (
        "Defective"
        if anomaly_score >= threshold
        else "Normal"
    )

    # Normalize anomaly map for visualization
    normalized_map = (
        (anomaly_map - anomaly_map.min()) /
        (anomaly_map.max() - anomaly_map.min() + 1e-8)
    )

    heatmap = (normalized_map * 255).astype(np.uint8)


    # ======================================
    # 2. U-NET DEFECT SEGMENTATION
    # ======================================

    unet_tensor = (
        unet_transform(image)
        .unsqueeze(0)
        .to(DEVICE)
    )

    with torch.no_grad():

        segmentation_logits = unet_model(unet_tensor)

        probabilities = torch.sigmoid(segmentation_logits)

        predicted_mask = (
            probabilities > 0.5
        ).float()

    # Enforce an empty mask for PatchCore Normal predictions
    if prediction == "Normal":
        predicted_mask = torch.zeros_like(predicted_mask)

    segmentation_mask = (
        predicted_mask.squeeze().cpu().numpy() * 255
    ).astype(np.uint8)

    defect_area = (
        np.count_nonzero(segmentation_mask) /
        segmentation_mask.size
    ) * 100


    # ======================================
    # 3. DEFECT TYPE CLASSIFICATION
    # ======================================

    defect_type = "No defect detected"
    classification_confidence = 0.0

    if prediction == "Defective":

        classifier_tensor = (
            classifier_transform(image)
            .unsqueeze(0)
            .to(DEVICE)
        )

        with torch.no_grad():

            classifier_logits = defect_classifier(
                classifier_tensor
            )

            # Keep only classes belonging to selected product
            allowed_indices = PRODUCT_CLASS_INDICES[product]

            product_logits = classifier_logits[
                0, allowed_indices
            ]

            product_probabilities = torch.softmax(
                product_logits,
                dim=0
            )

            best_local_index = torch.argmax(
                product_probabilities
            ).item()

            predicted_class_index = allowed_indices[
                best_local_index
            ]

            full_class_name = CLASS_NAMES[
                predicted_class_index
            ]

            # Remove product prefix from class name
            defect_type = full_class_name[
                len(product) + 1:
            ]

            classification_confidence = (
                product_probabilities[
                    best_local_index
                ].item() * 100
            )


    # ======================================
    # 4. RETURN ALL RESULTS
    # ======================================

    return {
        "product": product,
        "prediction": prediction,

        "anomaly_score": round(anomaly_score, 6),
        "threshold": round(threshold, 6),

        "defect_type": defect_type,
        "classification_confidence": round(
            classification_confidence, 2
        ),

        "defect_area_percentage": round(
            defect_area, 2
        ),

        "heatmap": heatmap.tolist(),
        "segmentation_mask": segmentation_mask.tolist()
    }
