
import torch
import torch.nn as nn
from torchvision import models


# ==========================================
# VISIONINSPECT DEFECT CLASSIFIER
# ResNet18 Transfer Learning
# ==========================================

NUM_CLASSES = 23


class DefectClassifier(nn.Module):

    def __init__(self, num_classes=NUM_CLASSES):

        super().__init__()

        # Load pretrained ResNet18
        self.model = models.resnet18(
            weights=models.ResNet18_Weights.DEFAULT
        )

        # Replace final classification layer
        input_features = self.model.fc.in_features

        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(input_features, num_classes)
        )

    def forward(self, x):

        return self.model(x)


# ==========================================
# CLASS LABELS
# ==========================================

CLASS_NAMES = [
    "bottle_good",
    "bottle_broken_large",
    "bottle_broken_small",
    "bottle_contamination",

    "cable_good",
    "cable_bent_wire",
    "cable_cable_swap",
    "cable_combined",
    "cable_cut_inner_insulation",
    "cable_cut_outer_insulation",
    "cable_missing_cable",
    "cable_missing_wire",
    "cable_poke_insulation",

    "hazelnut_good",
    "hazelnut_crack",
    "hazelnut_cut",
    "hazelnut_hole",
    "hazelnut_print",

    "metal_nut_good",
    "metal_nut_bent",
    "metal_nut_color",
    "metal_nut_flip",
    "metal_nut_scratch"
]


if __name__ == "__main__":

    model = DefectClassifier()

    print("Defect classifier created successfully!")
    print("Number of classes:", len(CLASS_NAMES))
    print("Total parameters:",
          sum(p.numel() for p in model.parameters()))

    print("\nSupported classes:")

    for name in CLASS_NAMES:
        print("-", name)

