
import os
import copy
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from sklearn.metrics import accuracy_score, classification_report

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

DATA_DIR = os.path.join(
    BASE_DIR, "backend", "models", "dataset"
)

MODEL_DIR = os.path.join(
    BASE_DIR, "backend", "models"
)

TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
VAL_CSV = os.path.join(DATA_DIR, "validation.csv")

MODEL_PATH = os.path.join(
    MODEL_DIR, "defect_classifier_best.pth"
)

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
PATIENCE = 7

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# IMAGE TRANSFORMS
# ==========================================

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(
        brightness=0.15,
        contrast=0.15
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

val_transform = transforms.Compose([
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

class DefectDataset(Dataset):

    def __init__(self, csv_path, transform):

        self.data = pd.read_csv(csv_path)
        self.transform = transform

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

        image = self.transform(image)

        class_name = (
            str(row["product"]) + "_" +
            str(row["defect_type"])
        )

        label = self.class_to_idx[class_name]

        return image, label


# ==========================================
# LOAD DATA
# ==========================================

train_dataset = DefectDataset(
    TRAIN_CSV,
    train_transform
)

val_dataset = DefectDataset(
    VAL_CSV,
    val_transform
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Number of classes:", len(CLASS_NAMES))
print("Device:", DEVICE)



# ==========================================
# CLASS WEIGHTS
# ==========================================

train_df = pd.read_csv(TRAIN_CSV)

class_weights = []

for class_name in CLASS_NAMES:

    # Match the complete product prefix
    matching_product = next(
        (
            product for product in ["metal_nut", "hazelnut", "bottle", "cable"]
            if class_name.startswith(product + "_")
        ),
        None
    )

    if matching_product is None:
        raise ValueError(
            f"Unknown product in class name: {class_name}"
        )

    # Extract defect type after the product prefix
    defect_type = class_name[len(matching_product) + 1:]

    count = len(
        train_df[
            (train_df["product"] == matching_product) &
            (train_df["defect_type"] == defect_type)
        ]
    )

    if count == 0:
        raise ValueError(
            f"No training images found for {class_name}"
        )

    weight = len(train_dataset) / (
        len(CLASS_NAMES) * count
    )

    class_weights.append(weight)


class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print("\nClass weights calculated successfully!")


# ==========================================
# MODEL
# ==========================================

model = DefectClassifier().to(DEVICE)

# Freeze backbone initially
for name, parameter in model.named_parameters():

    if not name.startswith("model.fc"):
        parameter.requires_grad = False

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LEARNING_RATE,
    weight_decay=0.0001
)


# ==========================================
# TRAINING AND VALIDATION
# ==========================================

best_accuracy = 0.0
best_loss = float("inf")
best_weights = copy.deepcopy(model.state_dict())

epochs_without_improvement = 0

for epoch in range(EPOCHS):

    # ---------------- TRAIN ----------------

    model.train()

    train_loss = 0.0
    train_predictions = []
    train_labels = []

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        train_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_predictions.extend(
            predictions.cpu().tolist()
        )

        train_labels.extend(
            labels.cpu().tolist()
        )

    train_loss /= len(train_loader)

    train_accuracy = accuracy_score(
        train_labels,
        train_predictions
    )


    # ---------------- VALIDATE ----------------

    model.eval()

    val_loss = 0.0
    val_predictions = []
    val_labels = []

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            val_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            val_predictions.extend(
                predictions.cpu().tolist()
            )

            val_labels.extend(
                labels.cpu().tolist()
            )

    val_loss /= len(val_loader)

    val_accuracy = accuracy_score(
        val_labels,
        val_predictions
    )


    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.4f}"
    )


    # ---------------- SAVE BEST MODEL ----------------

    if val_loss < best_loss:

        best_loss = val_loss
        best_accuracy = val_accuracy

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            best_weights,
            MODEL_PATH
        )

        print("Best model saved!")

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1


    # ---------------- EARLY STOPPING ----------------

    if epochs_without_improvement >= PATIENCE:

        print("Early stopping triggered.")
        break


# ==========================================
# FINAL RESULTS
# ==========================================

model.load_state_dict(best_weights)

model.eval()

print("\nTraining completed!")
print("Best validation loss:", round(best_loss, 4))
print("Best validation accuracy:", round(best_accuracy, 4))
print("Saved model:", MODEL_PATH)


# ==========================================
# CLASSIFICATION REPORT
# ==========================================

all_predictions = []
all_labels = []

with torch.no_grad():

    for images, labels in val_loader:

        images = images.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().tolist()
        )

        all_labels.extend(
            labels.tolist()
        )

print("\nClassification Report:\n")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0
    )
)
