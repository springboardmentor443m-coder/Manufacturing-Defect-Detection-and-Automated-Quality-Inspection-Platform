
from pathlib import Path

import torch
import torch.nn as nn
import torchvision.models as tv_models

from src.models.models import (
    SegFormerB2,
    PatchCoreResNet18
)


class VisionAIModelLoader:

    def __init__(self, project_root=None):

        self.root = Path(
            project_root
            if project_root is not None
            else Path(__file__).resolve().parents[2]
        )

        self.checkpoint_dir = self.root / "checkpoints"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.categories = ["cable", "capsule", "hazelnut"]

    def load_classification(self, category):

        path = (
            self.checkpoint_dir
            / "final_classification_models"
            / "resnet18"
            / f"{category}_best.pth"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        model = tv_models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()

        return model, checkpoint["class_to_idx"]

    def load_segmentation(self, category):

        path = (
            self.checkpoint_dir
            / "segformer_b2"
            / f"{category}_best.pth"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )

        model = SegFormerB2()
        model.load_state_dict(checkpoint["model_state_dict"])

        model.to(self.device)
        model.eval()

        return model

    def load_patchcore(self, category):

        path = (
            self.checkpoint_dir
            / "patchcore_resnet18"
            / f"{category}_memory_bank.pt"
        )

        if not path.exists():
            raise FileNotFoundError(path)

        memory_bank = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

        if isinstance(memory_bank, dict):
            raise ValueError(
                "PatchCore memory bank is a dictionary. "
                "Inspect its keys before using it."
            )

        if not isinstance(memory_bank, torch.Tensor):
            raise TypeError(
                f"Unexpected memory bank type: {type(memory_bank)}"
            )

        return memory_bank

    def load_category(self, category):

        category = category.lower()

        if category not in self.categories:
            raise ValueError(
                f"Unsupported category: {category}"
            )

        classifier, class_mapping = self.load_classification(category)
        segmenter = self.load_segmentation(category)
        memory_bank = self.load_patchcore(category)

        return {
            "category": category,
            "classifier": classifier,
            "class_mapping": class_mapping,
            "segmenter": segmenter,
            "memory_bank": memory_bank,
            "device": self.device
        }
