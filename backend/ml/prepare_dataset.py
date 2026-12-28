
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance

import random
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from backend.ml.unet_model import UNet


# -------------------------------------------------
# Configuration
# -------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "backend" / "models" / "dataset"
MODEL_DIR = ROOT / "backend" / "models"

IMAGE_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 30
LEARNING_RATE = 0.0001
PATIENCE = 6

DEVICE = torch.device("cpu")

MODEL_DIR.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# Dataset with synchronized augmentation
# -------------------------------------------------

class DefectDataset(Dataset):

    def __init__(self, csv_path, augment=False):
        self.df = pd.read_csv(csv_path)
        self.augment = augment

        self.image_transform = transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):

        row = self.df.iloc[index]

        image = Image.open(
            row["image_path"]
        ).convert("RGB")

        if row["label"] == 1:

            mask = Image.open(
                row["mask_path"]
            ).convert("L")

        else:

            mask = Image.new(
                "L",
                image.size,
                0
            )

        image = image.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.BILINEAR
        )

        mask = mask.resize(
            (IMAGE_SIZE, IMAGE_SIZE),
            Image.Resampling.NEAREST
        )

        # Apply identical geometric changes
        if self.augment:

            if random.random() < 0.5:
                image = image.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )
                mask = mask.transpose(
                    Image.Transpose.FLIP_LEFT_RIGHT
                )

            if random.random() < 0.5:
                image = image.transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                )
                mask = mask.transpose(
                    Image.Transpose.FLIP_TOP_BOTTOM
                )

            rotations = random.choice([0, 90, 180, 270])

            image = image.rotate(rotations)
            mask = mask.rotate(rotations)

            # Change image appearance only
            if random.random() < 0.5:
                image = ImageEnhance.Brightness(
                    image
                ).enhance(random.uniform(0.85, 1.15))

            if random.random() < 0.5:
                image = ImageEnhance.Contrast(
                    image
                ).enhance(random.uniform(0.85, 1.15))

        image = self.image_transform(image)

        mask = np.array(mask, dtype=np.uint8)
        mask = (mask > 0).astype(np.float32)

        mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


# -------------------------------------------------
# Tversky + BCE Loss
# -------------------------------------------------

class TverskyBCELoss(nn.Module):

    def __init__(self, alpha=0.3, beta=0.7):
        super().__init__()

        self.alpha = alpha
        self.beta = beta

        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, predictions, targets):

        bce_loss = self.bce(predictions, targets)

        probabilities = torch.sigmoid(predictions)

        tp = (probabilities * targets).sum(
            dim=(1, 2, 3)
        )

        fp = (
            probabilities * (1 - targets)
        ).sum(dim=(1, 2, 3))

        fn = (
            (1 - probabilities) * targets
        ).sum(dim=(1, 2, 3))

        tversky = (
            tp + 1e-6
        ) / (
            tp
            + self.alpha * fp
            + self.beta * fn
            + 1e-6
        )

        tversky_loss = 1 - tversky.mean()

        return bce_loss + tversky_loss


# -------------------------------------------------
# Training
# -------------------------------------------------

def train():

    print("Device:", DEVICE)

    train_dataset = DefectDataset(
        DATA_DIR / "train.csv",
        augment=True
    )

    val_dataset = DefectDataset(
        DATA_DIR / "validation.csv",
        augment=False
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

    model = UNet().to(DEVICE)

    criterion = TverskyBCELoss(
        alpha=0.3,
        beta=0.7
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    best_val_loss = float("inf")
    epochs_without_improvement = 0

    for epoch in range(EPOCHS):

        model.train()
        train_loss = 0.0

        for images, masks in train_loader:

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, masks)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # Validation
        model.eval()
        val_loss = 0.0

        with torch.no_grad():

            for images, masks in val_loader:

                images = images.to(DEVICE)
                masks = masks.to(DEVICE)

                outputs = model(images)

                loss = criterion(outputs, masks)

                val_loss += loss.item()

        val_loss /= len(val_loader)

        print(
            f"Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:

            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                MODEL_DIR / "unet_best.pth"
            )

            print("Best U-Net model saved!")

        else:

            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:

            print("Early stopping triggered.")
            break

    print("\nTraining completed!")
    print("Best validation loss:", best_val_loss)


if __name__ == "__main__":
    train()
