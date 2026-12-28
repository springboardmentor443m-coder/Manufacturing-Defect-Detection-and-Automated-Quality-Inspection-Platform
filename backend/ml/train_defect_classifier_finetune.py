
import os
import copy
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import accuracy_score, f1_score, classification_report

from backend.ml.defect_classifier import DefectClassifier, CLASS_NAMES


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)

DATA_DIR = os.path.join(BASE_DIR, "backend", "models", "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "backend", "models")

TRAIN_CSV = os.path.join(DATA_DIR, "train.csv")
VAL_CSV = os.path.join(DATA_DIR, "validation.csv")

BASELINE_PATH = os.path.join(
    MODEL_DIR, "defect_classifier_baseline.pth"
)

OUTPUT_PATH = os.path.join(
    MODEL_DIR, "defect_classifier_finetuned_best.pth"
)

BATCH_SIZE = 8
EPOCHS = 25
PATIENCE = 7
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

print("Device:", DEVICE)


# ==========================================
# CHECK CHECKPOINT
# ==========================================

if not os.path.exists(BASELINE_PATH):
    raise FileNotFoundError(
        "Baseline checkpoint not found: " + BASELINE_PATH
    )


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
    TRAIN_CSV, train_transform
)

val_dataset = DefectDataset(
    VAL_CSV, val_transform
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


# ==========================================
# CLASS WEIGHTS
# ==========================================

train_df = pd.read_csv(TRAIN_CSV)

products = ["metal_nut", "hazelnut", "bottle", "cable"]

class_weights = []

for class_name in CLASS_NAMES:

    product = next(
        (
            p for p in products
            if class_name.startswith(p + "_")
        ),
        None
    )

    if product is None:
        raise ValueError("Unknown class: " + class_name)

    defect_type = class_name[len(product) + 1:]

    count = len(
        train_df[
            (train_df["product"] == product) &
            (train_df["defect_type"] == defect_type)
        ]
    )

    if count == 0:
        raise ValueError("Missing training class: " + class_name)

    class_weights.append(
        len(train_dataset) / (len(CLASS_NAMES) * count)
    )

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(DEVICE)

print("Class weights calculated successfully!")


# ==========================================
# LOAD BASELINE MODEL
# ==========================================

model = DefectClassifier().to(DEVICE)

checkpoint = torch.load(
    BASELINE_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)

print("Baseline classifier loaded successfully!")


# ==========================================
# FREEZE EARLY LAYERS
# ==========================================

for parameter in model.parameters():
    parameter.requires_grad = False

# Fine-tune ResNet18 layer4
for parameter in model.model.layer4.parameters():
    parameter.requires_grad = True

# Train classification head
for parameter in model.model.fc.parameters():
    parameter.requires_grad = True

print("Frozen: ResNet18 layers 1, 2 and 3")
print("Trainable: ResNet18 layer4 and classification head")


# ==========================================
# LOSS AND OPTIMIZER
# ==========================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = optim.AdamW(
    [
        {
            "params": model.model.layer4.parameters(),
            "lr": 0.00001
        },
        {
            "params": model.model.fc.parameters(),
            "lr": 0.0001
        }
    ],
    weight_decay=0.0001
)

scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="max",
    factor=0.5,
    patience=3
)


# ==========================================
# EVALUATION FUNCTION
# ==========================================

def evaluate():

    model.eval()

    all_predictions = []
    all_labels = []
    total_loss = 0.0

    with torch.no_grad():

        for images, labels in val_loader:

            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)

            loss = criterion(outputs, labels)

            total_loss += loss.item()

            predictions = outputs.argmax(dim=1)

            all_predictions.extend(
                predictions.cpu().tolist()
            )

            all_labels.extend(
                labels.cpu().tolist()
            )

    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        average="macro",
        zero_division=0
    )

    return (
        total_loss / len(val_loader),
        accuracy,
        macro_f1,
        all_labels,
        all_predictions
    )


# ==========================================
# TRAINING
# ==========================================

best_macro_f1 = -1.0
best_val_loss = float("inf")
best_weights = copy.deepcopy(model.state_dict())

epochs_without_improvement = 0

for epoch in range(EPOCHS):

    model.train()

    # Keep frozen layers' BatchNorm statistics unchanged
    model.model.conv1.eval()
    model.model.bn1.eval()
    model.model.layer1.eval()
    model.model.layer2.eval()
    model.model.layer3.eval()

    running_loss = 0.0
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

        running_loss += loss.item()

        predictions = outputs.argmax(dim=1)

        train_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        train_labels.extend(
            labels.cpu().tolist()
        )

    train_loss = running_loss / len(train_loader)

    train_accuracy = accuracy_score(
        train_labels, train_predictions
    )

    val_loss, val_accuracy, val_macro_f1, _, _ = evaluate()

    scheduler.step(val_macro_f1)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy:.4f} "
        f"Macro F1: {val_macro_f1:.4f}"
    )

    # Save best model using macro F1
    improved = (
        val_macro_f1 > best_macro_f1 or
        (
            val_macro_f1 == best_macro_f1 and
            val_loss < best_val_loss
        )
    )

    if improved:

        best_macro_f1 = val_macro_f1
        best_val_loss = val_loss

        best_weights = copy.deepcopy(
            model.state_dict()
        )

        torch.save(
            best_weights,
            OUTPUT_PATH
        )

        print("Fine-tuned best model saved!")

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:

        print("Early stopping triggered.")
        break


# ==========================================
# FINAL EVALUATION
# ==========================================

model.load_state_dict(best_weights)

val_loss, val_accuracy, val_macro_f1, labels, predictions = evaluate()

print("\nFine-tuning completed!")
print("Best validation accuracy:", round(val_accuracy, 4))
print("Best macro F1:", round(val_macro_f1, 4))
print("Best validation loss:", round(val_loss, 4))
print("Saved model:", OUTPUT_PATH)

print("\nClassification Report:\n")

print(
    classification_report(
        labels,
        predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0
    )
)
