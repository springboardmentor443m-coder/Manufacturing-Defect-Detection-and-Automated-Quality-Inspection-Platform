
import os
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from backend.ml.defect_classifier import (
    DefectClassifier,
    CLASS_NAMES
)


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_DIR = os.path.join(BASE_DIR, "backend", "models", "dataset")

MODEL_PATH = os.path.join(
    BASE_DIR,
    "backend",
    "models",
    "defect_classifier_finetuned_best.pth"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "backend",
    "models",
    "product_aware_evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

VAL_CSV = os.path.join(DATA_DIR, "validation.csv")


# ==========================================
# PRODUCT-SPECIFIC CLASSES
# ==========================================

PRODUCT_CLASSES = {
    product: [
        i for i, name in enumerate(CLASS_NAMES)
        if name.startswith(product + "_")
    ]
    for product in [
        "bottle",
        "cable",
        "hazelnut",
        "metal_nut"
    ]
}


# ==========================================
# IMAGE TRANSFORM
# ==========================================

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# ==========================================
# VALIDATION DATASET
# ==========================================

class ValidationDataset(Dataset):

    def __init__(self):
        self.data = pd.read_csv(VAL_CSV)

        self.class_to_idx = {
            name: index
            for index, name in enumerate(CLASS_NAMES)
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        row = self.data.iloc[index]

        image = Image.open(
            row["image_path"]
        ).convert("RGB")

        image = transform(image)

        class_name = (
            str(row["product"]) + "_" +
            str(row["defect_type"])
        )

        label = self.class_to_idx[class_name]

        return image, label, str(row["product"])


# ==========================================
# LOAD MODEL
# ==========================================

model = DefectClassifier().to(DEVICE)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

print("Fine-tuned classifier loaded successfully!")


# ==========================================
# LOAD VALIDATION DATA
# ==========================================

dataset = ValidationDataset()

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)


# ==========================================
# PRODUCT-AWARE PREDICTION
# ==========================================

all_labels = []
all_predictions = []
all_products = []
all_confidences = []

with torch.no_grad():

    for images, labels, products in loader:

        images = images.to(DEVICE)

        outputs = model(images)

        for i, product in enumerate(products):

            allowed_indices = PRODUCT_CLASSES[product]

            # Keep only the selected product's class scores
            product_logits = outputs[i, allowed_indices]

            product_probabilities = torch.softmax(
                product_logits,
                dim=0
            )

            local_prediction = product_probabilities.argmax().item()

            predicted_class = allowed_indices[local_prediction]

            confidence = product_probabilities[local_prediction].item()

            all_predictions.append(predicted_class)
            all_labels.append(labels[i].item())
            all_products.append(product)
            all_confidences.append(confidence)


# ==========================================
# OVERALL RESULTS
# ==========================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    labels=list(range(len(CLASS_NAMES))),
    average="macro",
    zero_division=0
)

print("\nPRODUCT-AWARE CLASSIFICATION RESULTS")
print("------------------------------------")
print("Validation images:", len(dataset))
print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))


# ==========================================
# PRODUCT-WISE RESULTS
# ==========================================

print("\nPRODUCT-WISE RESULTS")

for product in PRODUCT_CLASSES:

    indices = [
        i for i, p in enumerate(all_products)
        if p == product
    ]

    labels = [all_labels[i] for i in indices]
    predictions = [all_predictions[i] for i in indices]

    product_accuracy = accuracy_score(
        labels,
        predictions
    )

    product_f1 = f1_score(
        labels,
        predictions,
        labels=PRODUCT_CLASSES[product],
        average="macro",
        zero_division=0
    )

    print(
        f"{product:12s} "
        f"Accuracy: {product_accuracy:.4f} "
        f"Macro F1: {product_f1:.4f}"
    )

    print(
        classification_report(
            labels,
            predictions,
            labels=PRODUCT_CLASSES[product],
            target_names=[
                CLASS_NAMES[i]
                for i in PRODUCT_CLASSES[product]
            ],
            zero_division=0
        )
    )


# ==========================================
# SAVE RESULTS
# ==========================================

results = []

for i in range(len(all_labels)):

    results.append({
        "product": all_products[i],
        "actual_defect": CLASS_NAMES[all_labels[i]],
        "predicted_defect": CLASS_NAMES[all_predictions[i]],
        "confidence": round(all_confidences[i], 4),
        "correct": all_labels[i] == all_predictions[i]
    })

results_df = pd.DataFrame(results)

results_path = os.path.join(
    OUTPUT_DIR,
    "product_aware_predictions.csv"
)

results_df.to_csv(results_path, index=False)

print("\nResults saved to:", results_path)
