
import os
import pandas as pd
import torch
import numpy as np

from PIL import Image
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader

from sklearn.metrics import confusion_matrix, classification_report

from backend.ml.defect_classifier import DefectClassifier, CLASS_NAMES


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_DIR = os.path.join(BASE_DIR, "backend", "models", "dataset")
MODEL_PATH = os.path.join(
    BASE_DIR, "backend", "models",
    "defect_classifier_finetuned_best.pth"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "backend", "models", "error_analysis")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

VAL_CSV = os.path.join(DATA_DIR, "validation.csv")


# ==========================================
# TRANSFORM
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
# DATASET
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

        return image, label, index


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
print("Device:", DEVICE)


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

all_predictions = []
all_labels = []
all_confidences = []
all_indices = []


# ==========================================
# PREDICTION
# ==========================================

with torch.no_grad():

    for images, labels, indices in loader:

        images = images.to(DEVICE)

        outputs = model(images)

        probabilities = torch.softmax(outputs, dim=1)

        confidences, predictions = probabilities.max(dim=1)

        all_predictions.extend(predictions.cpu().tolist())
        all_labels.extend(labels.tolist())
        all_confidences.extend(confidences.cpu().tolist())
        all_indices.extend(indices.tolist())


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

print("\nCLASSIFICATION REPORT\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0
    )
)


# ==========================================
# CONFUSION MATRIX
# ==========================================

matrix = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(CLASS_NAMES)))
)

matrix_df = pd.DataFrame(
    matrix,
    index=CLASS_NAMES,
    columns=CLASS_NAMES
)

matrix_path = os.path.join(
    OUTPUT_DIR, "confusion_matrix.csv"
)

matrix_df.to_csv(matrix_path)

print("Confusion matrix saved:", matrix_path)


# ==========================================
# MISCLASSIFIED IMAGES
# ==========================================

validation_df = pd.read_csv(VAL_CSV)

errors = []

for true_idx, pred_idx, confidence, row_idx in zip(
    all_labels,
    all_predictions,
    all_confidences,
    all_indices
):

    if true_idx != pred_idx:

        row = validation_df.iloc[row_idx]

        errors.append({
            "image_path": row["image_path"],
            "product": row["product"],
            "actual_defect": CLASS_NAMES[true_idx],
            "predicted_defect": CLASS_NAMES[pred_idx],
            "confidence": round(confidence, 4)
        })


errors_df = pd.DataFrame(errors)

errors_path = os.path.join(
    OUTPUT_DIR, "misclassified_images.csv"
)

errors_df.to_csv(errors_path, index=False)

print("\nTotal validation images:", len(dataset))
print("Misclassified images:", len(errors_df))
print("Correct predictions:", len(dataset) - len(errors_df))

print("\nMisclassified image details:\n")

if len(errors_df) > 0:
    print(errors_df.to_string(index=False))
else:
    print("No misclassified images!")


print("\nFiles saved in:", OUTPUT_DIR)
