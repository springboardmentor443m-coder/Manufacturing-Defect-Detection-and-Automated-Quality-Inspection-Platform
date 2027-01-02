import gc
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms

from src.models.models import PatchCoreResNet18


class VisionAIPredictor:

    def __init__(self, model_loader):

        self.loader = model_loader
        self.device = model_loader.device

        # ResNet18 classification preprocessing
        self.classification_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        # SegFormer and PatchCore preprocessing
        self.inspection_size = 256

    # --------------------------------------------------
    # COMMON IMAGE LOADER
    # --------------------------------------------------

    def _load_image(self, image):

        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")

        elif isinstance(image, np.ndarray):
            image = Image.fromarray(
                image.astype(np.uint8)
            ).convert("RGB")

        elif isinstance(image, Image.Image):
            image = image.convert("RGB")

        else:
            raise TypeError(
                "Image must be a PIL image, NumPy array or image path."
            )

        return image

    def _validate_category(self, category):

        category = category.lower()

        if category not in self.loader.categories:
            raise ValueError(
                f"Unsupported category: {category}. "
                f"Available categories: {self.loader.categories}"
            )

        return category

    def _inspection_tensor(self, image):

        image = self._load_image(image)

        image = image.resize(
            (self.inspection_size, self.inspection_size)
        )

        array = np.asarray(
            image, dtype=np.float32
        ) / 255.0

        tensor = torch.from_numpy(
            array.transpose(2, 0, 1).copy()
        ).unsqueeze(0)

        return tensor.to(self.device)

    # --------------------------------------------------
    # 1. RESNET18 CLASSIFICATION
    # --------------------------------------------------

    def predict_classification(self, image, category):

        category = self._validate_category(category)

        model, class_mapping = self.loader.load_classification(
            category
        )

        image = self._load_image(image)

        tensor = self.classification_transform(image)
        tensor = tensor.unsqueeze(0).to(self.device)

        try:
            with torch.inference_mode():

                logits = model(tensor)

                probabilities = torch.softmax(
                    logits, dim=1
                )[0]

            idx_to_class = {
                index: label
                for label, index in class_mapping.items()
            }

            predicted_index = int(
                probabilities.argmax().item()
            )

            predicted_label = idx_to_class[predicted_index]

            return {
                "model": "resnet18",
                "category": category,
                "prediction": predicted_label,
                "confidence": round(
                    float(
                        probabilities[predicted_index].item()
                    ) * 100,
                    2
                ),
                "class_probabilities": {
                    idx_to_class[i]: round(
                        float(probabilities[i].item()) * 100,
                        2
                    )
                    for i in range(len(probabilities))
                }
            }

        finally:
            del model, tensor
            gc.collect()

    # --------------------------------------------------
    # 2. SEGFORMER-B2 SEGMENTATION
    # --------------------------------------------------

    def predict_segmentation(self, image, category):

        category = self._validate_category(category)

        model = self.loader.load_segmentation(category)

        tensor = self._inspection_tensor(image)

        try:
            with torch.inference_mode():

                logits = model(tensor)

                probability_map = torch.sigmoid(logits)

                probability_map = probability_map.squeeze().cpu().numpy()

            binary_mask = (
                probability_map >= 0.5
            ).astype(np.uint8)

            return {
                "model": "segformer_b2",
                "category": category,
                "threshold": 0.5,
                "defect_pixel_percentage": round(
                    float(binary_mask.mean() * 100), 2
                ),
                "probability_map": probability_map,
                "binary_mask": binary_mask
            }

        finally:
            del model, tensor
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --------------------------------------------------
    # 3. PATCHCORE ANOMALY DETECTION
    # --------------------------------------------------

    def predict_patchcore(self, image, category):

        category = self._validate_category(category)

        memory_bank = self.loader.load_patchcore(category)

        model = PatchCoreResNet18().to(self.device)
        model.eval()

        tensor = self._inspection_tensor(image)

        try:
            with torch.inference_mode():

                features = model(tensor)

                _, channels, height, width = features.shape

                query = features.permute(
                    0, 2, 3, 1
                ).reshape(-1, channels)

                query = query.cpu()

                memory_bank = memory_bank.float().cpu()

                # Nearest-neighbour distance calculation
                distances = []

                for start in range(0, len(query), 256):

                    chunk = query[start:start + 256]

                    distance = torch.cdist(
                        chunk,
                        memory_bank
                    )

                    nearest_distance = distance.min(
                        dim=1
                    ).values

                    distances.append(nearest_distance)

                anomaly_map = torch.cat(
                    distances
                ).reshape(height, width)

                anomaly_map = F.interpolate(
                    anomaly_map[None, None].to(self.device),
                    size=(
                        self.inspection_size,
                        self.inspection_size
                    ),
                    mode="bilinear",
                    align_corners=False
                )

                anomaly_map = anomaly_map.squeeze().cpu().numpy()

            # Average the highest 1% of anomaly pixels
            flat = anomaly_map.reshape(-1)

            top_count = max(
                1, len(flat) // 100
            )

            anomaly_score = float(
                np.mean(
                    np.partition(
                        flat, -top_count
                    )[-top_count:]
                )
            )

            return {
                "model": "patchcore_resnet18",
                "category": category,
                "anomaly_score": anomaly_score,
                "anomaly_map": anomaly_map
            }

        finally:
            del model, memory_bank, tensor
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                