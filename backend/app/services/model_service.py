from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from cv2 import INTER_AREA, resize

from model import Inspector, decode_rgb
from product import ProductNet, SIZE


class UnknownProductError(ValueError):
    def __init__(self, product: str, score: float, minimum_score: float):
        self.product = product
        self.score = score
        self.minimum_score = minimum_score
        super().__init__(
            f"Product classification was uncertain (best match: {product}, "
            f"score: {score:.3f}). Select the product manually to continue."
        )


class ModelService:
    def __init__(
        self,
        inspectors: Dict[str, Inspector],
        classifier: ProductNet,
        classes: list,
        prototypes: torch.Tensor,
        minimum_score: float,
        device: str,
    ):
        self.inspectors = inspectors
        self.classifier = classifier
        self.classes = classes
        self.prototypes = prototypes.to(device).float()
        self.minimum_score = minimum_score
        self.device = device

    @classmethod
    def load(cls, model_dir: Path):
        classifier_path = model_dir / "classifier.pt"
        if not classifier_path.is_file():
            raise FileNotFoundError(f"Product classifier weights not found: {classifier_path}")

        artifact = torch.load(classifier_path, map_location="cpu", weights_only=True)
        classes = artifact["classes"]
        classifier = ProductNet(len(classes))
        classifier.load_state_dict(artifact["state"], strict=True)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        classifier.to(device).eval()

        inspectors = {}
        missing_models = []
        for product in classes:
            path = model_dir / f"{product}.pt"
            if not path.is_file():
                missing_models.append(path.name)
                continue
            inspectors[product] = Inspector.load(path, device=device)
        if missing_models:
            raise FileNotFoundError(
                f"Missing inspection model weights in {model_dir}: "
                + ", ".join(missing_models)
            )

        return cls(
            inspectors=inspectors,
            classifier=classifier,
            classes=classes,
            prototypes=artifact["protos"],
            minimum_score=float(artifact["min_sim"]),
            device=device,
        )

    @staticmethod
    def decode_image(data: bytes):
        return decode_rgb(data)

    def list_products(self):
        return [
            {
                "product": product,
                "model_status": inspector.cfg.get("status", "UNKNOWN"),
                "image_size": inspector.cfg["img_size"],
            }
            for product, inspector in self.inspectors.items()
        ]

    @torch.inference_mode()
    def classify(self, rgb: np.ndarray):
        image = resize(rgb, (SIZE, SIZE), interpolation=INTER_AREA)
        tensor = (
            torch.from_numpy(np.ascontiguousarray(image))
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .to(self.device)
            / 255
        )
        _, embedding = self.classifier(tensor)
        similarities = F.normalize(embedding, dim=1) @ F.normalize(
            self.prototypes, dim=1
        ).T
        index = int(similarities[0].argmax().item())
        score = float(similarities[0, index].item())
        return {
            "product": self.classes[index],
            "classification_score": round(score, 4),
            "minimum_score": round(self.minimum_score, 4),
            "recognized": score >= self.minimum_score,
        }

    def inspect(self, data: bytes, selected_product: Optional[str] = None):
        rgb = self.decode_image(data)
        classification = self.classify(rgb)

        if selected_product is None:
            if not classification["recognized"]:
                raise UnknownProductError(
                    classification["product"],
                    classification["classification_score"],
                    self.minimum_score,
                )
            product = classification["product"]
            product_source = "automatic"
        else:
            if selected_product not in self.inspectors:
                raise ValueError(f"Unsupported product: {selected_product}")
            product = selected_product
            product_source = "manual"

        result = self.inspectors[product].inspect(rgb)
        result.update(
            product=product,
            product_source=product_source,
            classification_score=classification["classification_score"],
        )
        return result
