from backend.ml.defect_classifier import DefectClassifier, CLASS_NAMES
from backend.ml.unet_model import UNet
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "visioninspect_final")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PRODUCTS = ["bottle", "cable", "hazelnut", "metal_nut"]


# ResNet18 feature extractor
class ResNetFeatureExtractor(nn.Module):

    def __init__(self):
        super().__init__()

        resnet = models.resnet18(weights=None)

        self.conv1 = resnet.conv1
        self.bn1 = resnet.bn1
        self.relu = resnet.relu
        self.maxpool = resnet.maxpool
        self.layer1 = resnet.layer1
        self.layer2 = resnet.layer2
        self.layer3 = resnet.layer3

    def forward(self, x):

        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)

        features_2 = self.layer2(x)
        features_3 = self.layer3(features_2)

        features_3 = F.interpolate(
            features_3,
            size=features_2.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        return torch.cat(
            [features_2, features_3],
            dim=1
        )


# Load feature extractor
feature_extractor = ResNetFeatureExtractor()

checkpoint_path = os.path.join(
    MODEL_DIR,
    "resnet_feature_extractor.pth"
)

checkpoint = torch.load(
    checkpoint_path,
    map_location=DEVICE,
    weights_only=True
)

feature_extractor.load_state_dict(checkpoint)
feature_extractor.to(DEVICE)
feature_extractor.eval()

for parameter in feature_extractor.parameters():
    parameter.requires_grad = False


# Load product-specific memory banks and thresholds
memory_banks = {}
thresholds = {}

for product in PRODUCTS:

    product_dir = os.path.join(MODEL_DIR, product)

    memory_bank = torch.load(
        os.path.join(product_dir, "memory_bank.pth"),
        map_location="cpu",
        weights_only=True
    )

    threshold = torch.load(
        os.path.join(product_dir, "threshold.pth"),
        map_location="cpu",
        weights_only=True
    )

    memory_banks[product] = memory_bank
    thresholds[product] = threshold.item()


print("VisionInspect AI models loaded successfully!")
print("Device:", DEVICE)
print("Products:", PRODUCTS)
# ==========================================
# Load U-Net segmentation model
# ==========================================

UNET_PATH = os.path.join(
    BASE_DIR,
    "backend",
    "models",
    "unet_best.pth"
)

unet_model = UNet()

unet_checkpoint = torch.load(
    UNET_PATH,
    map_location=DEVICE,
    weights_only=True
)

unet_model.load_state_dict(unet_checkpoint)
unet_model.to(DEVICE)
unet_model.eval()

for parameter in unet_model.parameters():
    parameter.requires_grad = False

print("U-Net segmentation model loaded successfully!")

# ==========================================
# Load Defect Classification Model
# ==========================================

CLASSIFIER_PATH = os.path.join(
    BASE_DIR,
    "backend",
    "models",
    "defect_classifier_finetuned_best.pth"
)

# Initialize the same architecture used during training
defect_classifier = DefectClassifier()

classifier_checkpoint = torch.load(
    CLASSIFIER_PATH,
    map_location=DEVICE,
    weights_only=True
)

defect_classifier.load_state_dict(classifier_checkpoint)
defect_classifier.to(DEVICE)
defect_classifier.eval()

for parameter in defect_classifier.parameters():
    parameter.requires_grad = False


# Product-specific classification labels
PRODUCT_CLASS_INDICES = {
    product: [
        index
        for index, class_name in enumerate(CLASS_NAMES)
        if class_name.startswith(product + "_")
    ]
    for product in PRODUCTS
}

print("Defect classification model loaded successfully!")
print("Number of defect classes:", len(CLASS_NAMES))
