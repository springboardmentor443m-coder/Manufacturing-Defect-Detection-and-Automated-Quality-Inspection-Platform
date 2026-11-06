"""PatchCore anomaly detection (Roth et al., "Towards Total Recall in Industrial Anomaly Detection", CVPR 2022).

How it works
1. A CNN pre-trained on ImageNet (ResNet-18 here) turns every image into a grid of
   patch descriptors, taken from two mid-level layers so they capture local texture
   *and* a bit of context.
2. Training only sees defect-free parts. All their patch descriptors go into a
   "memory bank", which is thinned out with greedy k-center coreset selection so it
   stays small and fast while still covering the variety of normal appearance.
3. At inspection time every patch of a new image is compared with its nearest
   neighbour in the memory bank. Patches far from anything "normal" are anomalous:
   the distances form the anomaly heatmap (localisation) and the largest one is the
   image anomaly score (detection).

No defect images are needed for training, which matches real production lines where
defects are rare and varied.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


class FeatureExtractor(nn.Module):
    """ResNet-18 trunk returning locally aware patch features from layer2 + layer3."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2, self.layer3 = net.layer2, net.layer3
        self.eval().requires_grad_(False)

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2 = self.layer2(self.stem(x))  # [B,128,H/8,W/8]
        f3 = self.layer3(f2)  # [B,256,H/16,W/16]
        # Local neighbourhood aggregation (3×3 average) makes each patch aware of its surroundings.
        f2 = F.avg_pool2d(f2, 3, stride=1, padding=1)
        f3 = F.avg_pool2d(f3, 3, stride=1, padding=1)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)  # [B,384,H/8,W/8]


def to_tensor(img_bgr: np.ndarray, size: int) -> torch.Tensor:
    rgb = cv2.cvtColor(cv2.resize(img_bgr, (size, size), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x = (rgb.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1))


def greedy_coreset(features: torch.Tensor, n: int, proj_dim: int = 128, seed: int = 0) -> torch.Tensor:
    """Greedy k-center selection on a random projection (as in the PatchCore paper)."""
    g = torch.Generator().manual_seed(seed)
    z = features
    if features.shape[1] > proj_dim:
        proj = torch.randn(features.shape[1], proj_dim, generator=g) / math.sqrt(proj_dim)
        z = features @ proj
    n = min(n, len(z))
    selected = [int(torch.randint(len(z), (1,), generator=g))]
    min_dist = torch.linalg.norm(z - z[selected[0]], dim=1)
    for _ in range(n - 1):
        i = int(torch.argmax(min_dist))
        selected.append(i)
        min_dist = torch.minimum(min_dist, torch.linalg.norm(z - z[i], dim=1))
    return torch.tensor(selected)


@dataclass
class Prediction:
    score: float  # raw image anomaly score
    normalized: float  # 0–100 where 50 == decision threshold
    is_defective: bool
    anomaly_map: np.ndarray  # float32, original image resolution
    regions: list[dict] = field(default_factory=list)
    inference_ms: float = 0.0


class PatchCore:
    def __init__(self, image_size: int = 224, pretrained: bool = True):
        self.image_size = image_size
        self.pretrained = pretrained
        self.extractor = FeatureExtractor(pretrained)
        self.memory_bank: torch.Tensor | None = None
        self.image_threshold: float | None = None
        self.pixel_threshold: float | None = None
        self.feature_hw: tuple[int, int] | None = None
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    # ----- feature helpers -----
    def _patches(self, images: list[np.ndarray]) -> torch.Tensor:
        x = torch.stack([to_tensor(im, self.image_size) for im in images])
        f = self.extractor(x)
        self.feature_hw = tuple(f.shape[-2:])
        return f.permute(0, 2, 3, 1).reshape(-1, f.shape[1])  # [B*H*W, C]

    # ----- training -----
    def fit(self, images, coreset_ratio: float = 0.01, max_patches: int = 80_000,
            batch_size: int = 8, progress=None, seed: int = 0) -> dict:
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        images = list(images)
        per_image = None
        chunks = []
        for i in range(0, len(images), batch_size):
            p = self._patches(images[i : i + batch_size])
            per_image = per_image or p.shape[0] // len(images[i : i + batch_size])
            # Random cap keeps peak memory bounded on large categories.
            keep = max(1, int(max_patches / max(len(images), 1)))
            if per_image > keep:
                n_img = len(images[i : i + batch_size])
                idx = np.concatenate([rng.choice(per_image, keep, replace=False) + j * per_image for j in range(n_img)])
                p = p[torch.from_numpy(idx)]
            chunks.append(p)
            if progress:
                progress(0.6 * min(1.0, (i + batch_size) / len(images)), "extracting features")
        bank = torch.cat(chunks)
        n_select = max(64, int(len(bank) * coreset_ratio)) if coreset_ratio < 1 else len(bank)
        if progress:
            progress(0.62, f"coreset selection ({n_select} of {len(bank)} patches)")
        self.memory_bank = bank[greedy_coreset(bank, n_select, seed=seed)].contiguous()
        return {"patches_seen": int(len(bank)), "memory_bank": int(len(self.memory_bank)),
                "fit_seconds": round(time.perf_counter() - t0, 2)}

    # ----- scoring -----
    def score_patches(self, images: list[np.ndarray]) -> tuple[torch.Tensor, torch.Tensor]:
        """One backbone pass → (patch features [N,P,C], nearest-neighbour distances [N,P]).

        Exposed so the defect-type classifier can reuse the same features instead of
        running the backbone a second time (Milestone 4 optimisation).
        """
        assert self.memory_bank is not None, "model is not trained"
        feats = self._patches(images)
        dists = torch.cdist(feats, self.memory_bank).min(dim=1).values
        n = len(images)
        return feats.reshape(n, -1, feats.shape[-1]), dists.reshape(n, -1)

    def anomaly_maps(self, images: list[np.ndarray], scored=None) -> tuple[np.ndarray, list[np.ndarray]]:
        """Image scores and full-resolution anomaly maps for a list of images."""
        _, dists = scored if scored is not None else self.score_patches(images)
        h, w = self.feature_hw
        dists = dists.reshape(len(images), h, w)
        scores, maps = [], []
        s = self.image_size
        for img, d in zip(images, dists.numpy()):
            # Smooth at model resolution (σ=4, as in the paper), then upscale: same result as
            # blurring at full resolution but ~20× cheaper on 900px images.
            m = cv2.GaussianBlur(cv2.resize(d.astype(np.float32), (s, s), interpolation=cv2.INTER_LINEAR), (0, 0), 4.0)
            if (img.shape[1], img.shape[0]) != (s, s):
                m = cv2.resize(m, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
            maps.append(m)
            scores.append(float(d.max()))
        return np.array(scores), maps

    def calibrate(self, good_images: list[np.ndarray]) -> dict:
        """Set thresholds from held-out defect-free images (no defect labels used)."""
        scores, maps = [], []
        for i in range(0, len(good_images), 8):
            s, m = self.anomaly_maps(good_images[i : i + 8])
            scores.extend(s)
            # Strided subsample keeps the true pixel distribution (averaging would shave off peaks).
            maps.extend(x[::4, ::4] for x in m)
        scores = np.array(scores)
        # Image threshold: 3σ above the normal score distribution.
        self.image_threshold = float(scores.mean() + 3 * scores.std(ddof=1 if len(scores) > 1 else 0))
        # Pixel threshold: top 0.1 % of normal pixel scores → ~0.1 % false-alarm pixels.
        self.pixel_threshold = float(np.percentile(np.concatenate([m.ravel() for m in maps]), 99.9))
        return {"heldout_scores": scores.round(4).tolist(), "image_threshold": self.image_threshold,
                "pixel_threshold": self.pixel_threshold}

    def normalize(self, score: float) -> float:
        return float(np.clip(score / self.image_threshold * 50.0, 0, 100))

    def localize(self, anomaly_map: np.ndarray, min_area: float = 0.001) -> list[dict]:
        """Turn the anomaly map into bounding boxes of connected anomalous regions.

        Runs at ≤256 px: box coordinates and areas are relative, and the map is already
        smooth (σ=4 at 224 px), so full resolution adds cost but no information.
        """
        scale = 256 / max(anomaly_map.shape)
        if scale < 1:
            anomaly_map = cv2.resize(anomaly_map, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
        h, w = anomaly_map.shape
        binary = (anomaly_map > self.pixel_threshold).astype(np.uint8)
        k = max(3, int(round(min(h, w) / 100)) | 1)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        regions = []
        for i in range(1, n):
            x, y, bw, bh, area = stats[i]
            if area / (h * w) < min_area:
                continue
            peak = float(anomaly_map[labels == i].max())
            regions.append({
                "x": round(x / w, 4), "y": round(y / h, 4), "w": round(bw / w, 4), "h": round(bh / h, 4),
                "area": round(area / (h * w), 5), "peak": round(self.normalize(peak), 1),
            })
        return sorted(regions, key=lambda r: -r["peak"])[:10]

    def predict(self, img: np.ndarray) -> Prediction:
        return self.predict_many([img])[0]

    def predict_many(self, images: list[np.ndarray]) -> list[Prediction]:
        """Batched inference: one backbone forward pass for the whole chunk.

        Each Prediction also carries `scored` = (features, distances) for that image so the
        classifier can build its descriptor without another forward pass.
        """
        t0 = time.perf_counter()
        feats, dists = self.score_patches(images)
        scores, maps = self.anomaly_maps(images, scored=(feats, dists))
        per_image_ms = (time.perf_counter() - t0) * 1000 / max(len(images), 1)
        out = []
        for k, (score, amap) in enumerate(zip(scores, maps)):
            t1 = time.perf_counter()
            defective = float(score) >= self.image_threshold
            regions = self.localize(amap) if defective else []
            p = Prediction(float(score), self.normalize(float(score)), defective, amap, regions,
                           round(per_image_ms + (time.perf_counter() - t1) * 1000, 1))
            p.scored = (feats[k : k + 1], dists[k : k + 1])
            out.append(p)
        return out

    # ----- persistence -----
    def state(self) -> dict:
        return {"memory_bank": self.memory_bank, "image_threshold": self.image_threshold,
                "pixel_threshold": self.pixel_threshold, "image_size": self.image_size,
                "pretrained": self.pretrained, "feature_hw": self.feature_hw}

    @classmethod
    def from_state(cls, state: dict) -> "PatchCore":
        m = cls(state["image_size"], state["pretrained"])
        m.memory_bank = state["memory_bank"]
        m.image_threshold = state["image_threshold"]
        m.pixel_threshold = state["pixel_threshold"]
        m.feature_hw = tuple(state["feature_hw"]) if state["feature_hw"] else None
        return m


def heatmap_rgba(anomaly_map: np.ndarray, pixel_threshold: float, size: int = 384) -> np.ndarray:
    """Colourised, semi-transparent heatmap for overlay in the UI (transparent where normal)."""
    scale = size / max(anomaly_map.shape)
    m = cv2.resize(anomaly_map, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    norm = np.clip(m / (pixel_threshold * 2.0), 0, 1)  # threshold maps to mid-scale
    color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    alpha = (np.clip((norm - 0.42) / 0.4, 0, 1) * 220).astype(np.uint8)  # fully transparent below ~threshold
    return np.dstack([color, alpha])
