
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torchvision.models import resnet18, ResNet18_Weights


class PatchCoreFeatureExtractor(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()

        self.register_buffer(
            "mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        self.layer1 = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
        )
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        self.eval()

        for parameter in self.parameters():
            parameter.requires_grad = False

    @torch.inference_mode()
    def forward(self, images):
        images = (images - self.mean) / self.std

        x = self.layer1(images)
        features_2 = self.layer2(x)
        features_3 = self.layer3(features_2)

        features_3 = F.interpolate(
            features_3,
            size=features_2.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )

        features = torch.cat(
            [features_2, features_3],
            dim=1,
        )

        return F.normalize(features, p=2, dim=1)


class PatchCore:
    def __init__(self, device="cpu", memory_bank=None, pretrained=True):
        self.device = torch.device(device)
        self.encoder = PatchCoreFeatureExtractor(
            pretrained=pretrained
        ).to(self.device)

        self.memory_bank = memory_bank

        if self.memory_bank is not None:
            self.memory_bank = self.memory_bank.to(self.device)

    @torch.inference_mode()
    def extract_features(self, images):
        images = images.to(self.device)
        features = self.encoder(images)

        batch, channels, height, width = features.shape

        return (
            features.permute(0, 2, 3, 1)
            .reshape(batch, height * width, channels)
        )

    @torch.inference_mode()
    def build_memory_bank(self, dataloader, max_memory=5000):
        feature_batches = []

        for images in dataloader:
            features = self.extract_features(images)
            feature_batches.append(
                features.reshape(-1, features.shape[-1]).cpu()
            )

        if not feature_batches:
            raise RuntimeError("The training dataloader is empty.")

        all_features = torch.cat(feature_batches, dim=0)

        if len(all_features) > max_memory:
            indices = torch.linspace(
                0,
                len(all_features) - 1,
                steps=max_memory,
            ).long()

            all_features = all_features[indices]

        self.memory_bank = all_features.to(self.device)

        return self.memory_bank

    @torch.inference_mode()
    def predict(self, images, neighbors=1):
        if self.memory_bank is None:
            raise RuntimeError(
                "Build or load the memory bank before prediction."
            )

        if neighbors < 1:
            raise ValueError("neighbors must be at least 1.")

        features = self.extract_features(images)
        flat_features = features.reshape(-1, features.shape[-1])

        chunk_size = 256
        score_chunks = []

        for feature_chunk in flat_features.split(chunk_size, dim=0):
            distances = torch.cdist(
                feature_chunk,
                self.memory_bank,
                p=2,
            )

            nearest_distances = distances.topk(
                k=min(neighbors, len(self.memory_bank)),
                largest=False,
                dim=1,
            ).values

            score_chunks.append(nearest_distances.mean(dim=1))

            del distances, nearest_distances

        scores = torch.cat(score_chunks, dim=0)

        batch, patches, channels = features.shape
        side = int(patches ** 0.5)

        if side * side != patches:
            raise RuntimeError("Feature map is not square.")

        patch_maps = scores.reshape(batch, 1, side, side)

        heatmaps = F.interpolate(
            patch_maps,
            size=(128, 128),
            mode="bilinear",
            align_corners=False,
        )

        anomaly_scores = heatmaps.flatten(1).amax(dim=1)

        return {
            "anomaly_scores": anomaly_scores,
            "heatmaps": heatmaps,
        }

    def save_memory_bank(self, path):
        if self.memory_bank is None:
            raise RuntimeError("No memory bank is available to save.")

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "memory_bank": self.memory_bank.cpu(),
                "feature_channels": 384,
                "backbone": "resnet18",
            },
            path,
        )

    def load_memory_bank(self, path):
        checkpoint = torch.load(
            path,
            map_location=self.device,
            weights_only=True,
        )

        if checkpoint.get("feature_channels") != 384:
            raise RuntimeError("Incompatible PatchCore memory bank.")

        self.memory_bank = checkpoint["memory_bank"].to(self.device)

        return self.memory_bank
