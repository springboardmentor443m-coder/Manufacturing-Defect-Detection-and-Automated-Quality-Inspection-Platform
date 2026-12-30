
import gc
import json
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from src.models.models import (
    build_segmentation_model,
    PatchCoreResNet18,
)


class IndustrialEnsemble:
    def __init__(self, project_root=None):
        self.root = Path(project_root or Path(__file__).resolve().parents[2])
        self.checkpoint_dir = self.root / "checkpoints"
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.segmentation_models = [
            "unet_resnet34",
            "deeplabv3plus_resnet50",
            "deeplabv3plus_resnet101",
            "segformer_b2",
        ]

        self.image_size = 256
        self.patchcore_model = None

    def preprocess(self, image):
        if isinstance(image, (str, Path)):
            image = Image.open(image).convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            elif image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            else:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(image)

        image = image.resize((self.image_size, self.image_size))
        array = np.asarray(image, dtype=np.float32) / 255.0

        tensor = torch.from_numpy(
            array.transpose(2, 0, 1).copy()
        ).unsqueeze(0)

        return tensor.to(self.device)

    def load_segmentation_model(self, model_name, category):
        model = build_segmentation_model(model_name)

        checkpoint_path = (
            self.checkpoint_dir
            / model_name
            / f"{category}_best.pth"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=False
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(self.device)
        model.eval()

        return model

    def segmentation_maps(self, tensor, category):
        maps = []

        for model_name in self.segmentation_models:
            model = self.load_segmentation_model(
                model_name, category
            )

            with torch.no_grad():
                logits = model(tensor)
                anomaly_map = torch.sigmoid(logits)

            maps.append(
                anomaly_map.squeeze().detach().cpu().numpy()
            )

            del model, logits, anomaly_map
            gc.collect()

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        return maps

    def patchcore_map(self, tensor, category):
        bank_path = (
            self.checkpoint_dir
            / "patchcore_resnet18"
            / f"{category}_memory_bank.pt"
        )

        if not bank_path.exists():
            raise FileNotFoundError(bank_path)

        bank = torch.load(
            bank_path,
            map_location="cpu",
            weights_only=True
        )

        model = PatchCoreResNet18().to(self.device)
        model.eval()

        with torch.no_grad():
            features = model(tensor)
            _, channels, height, width = features.shape

            query = features.permute(0, 2, 3, 1).reshape(-1, channels)
            query = query.cpu()

            # Nearest-neighbour distances in manageable chunks.
            distances = []

            for start in range(0, len(query), 256):
                chunk = query[start:start + 256]
                d = torch.cdist(chunk, bank)
                distances.append(d.min(dim=1).values)

            anomaly = torch.cat(distances).reshape(height, width)

            anomaly = F.interpolate(
                anomaly[None, None].to(self.device),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False
            )

            anomaly = anomaly.squeeze().cpu().numpy()

        del model, bank, features, query
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return anomaly

   
    def inspect(self, image, category):
        category = category.lower()

        calibration_path = (
            self.root / "configs" / "ensemble_calibration.json"
        )

        with open(calibration_path, "r") as f:
            calibration = json.load(f)

        if category not in calibration:
            raise ValueError(f"Unknown category: {category}")

        tensor = self.preprocess(image)

        segmentation = self.segmentation_maps(tensor, category)
        patchcore = self.patchcore_map(tensor, category)
        all_maps = segmentation + [patchcore]

        model_ranges = calibration[category]["model_ranges"]
        normalized_maps = []

        for anomaly_map, limits in zip(all_maps, model_ranges):
            low, high = limits
            normalized = np.clip(
                (anomaly_map - low) / max(high - low, 1e-8),
                0, 1
            )
            normalized_maps.append(normalized)

        final_map = np.mean(
            np.stack(normalized_maps, axis=0), axis=0
        )

        # Average the highest 1% of anomaly pixels.
        flat = final_map.reshape(-1)
        top_count = max(1, len(flat) // 100)
        score = float(np.mean(np.partition(flat, -top_count)[-top_count:]))

        threshold = calibration[category]["threshold"]
        decision = "DEFECT" if score >= threshold else "OK"

        heatmap = cv2.applyColorMap(
            (final_map * 255).astype(np.uint8),
            cv2.COLORMAP_JET
        )

        return {
            "category": category,
            "decision": decision,
            "score": score,
            "threshold": threshold,
            "confidence": round(score * 100, 2),
            "heatmap": heatmap,
            "anomaly_map": final_map,
            "individual_maps": normalized_maps,
        }
