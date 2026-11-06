"""Image Processing module (Milestone 2).

A configurable preprocessing pipeline (resize → noise removal → enhancement → sharpening)
plus handcrafted feature extraction used for quality analytics and reports.

The defect detection model (app/ml/patchcore.py) has its own fixed input transform
(resize + ImageNet normalisation); this module is what engineers use to inspect and
clean images, and what feeds the quality reports.
"""

from dataclasses import asdict, dataclass

import cv2
import numpy as np

DENOISE_METHODS = ("none", "median", "gaussian", "bilateral", "nlmeans")
ENHANCE_METHODS = ("none", "clahe", "equalize", "gamma")


@dataclass
class PipelineConfig:
    resize: int = 512  # longest side; 0 keeps original size
    denoise: str = "bilateral"
    enhance: str = "clahe"
    sharpen: bool = False
    clahe_clip: float = 2.0
    gamma: float = 1.2

    def validate(self) -> "PipelineConfig":
        if self.denoise not in DENOISE_METHODS:
            raise ValueError(f"denoise must be one of {DENOISE_METHODS}")
        if self.enhance not in ENHANCE_METHODS:
            raise ValueError(f"enhance must be one of {ENHANCE_METHODS}")
        if not 0 <= self.resize <= 2048:
            raise ValueError("resize must be between 0 and 2048")
        return self


def decode(data: bytes) -> np.ndarray:
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Not a readable image")
    return img


# ---------- individual steps ----------

def resize_longest(img: np.ndarray, side: int) -> np.ndarray:
    if side <= 0:
        return img
    scale = side / max(img.shape[:2])
    if scale >= 1:
        return img
    return cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def denoise(img: np.ndarray, method: str) -> np.ndarray:
    if method == "median":
        return cv2.medianBlur(img, 3)
    if method == "gaussian":
        return cv2.GaussianBlur(img, (0, 0), 1.0)
    if method == "bilateral":
        return cv2.bilateralFilter(img, d=7, sigmaColor=40, sigmaSpace=7)  # smooths noise, keeps edges
    if method == "nlmeans":
        return cv2.fastNlMeansDenoisingColored(img, None, 5, 5, 7, 21)
    return img


def enhance(img: np.ndarray, method: str, clahe_clip: float = 2.0, gamma: float = 1.2) -> np.ndarray:
    if method == "none":
        return img
    if method == "gamma":
        lut = np.array([((i / 255.0) ** (1 / gamma)) * 255 for i in range(256)], np.uint8)
        return cv2.LUT(img, lut)
    # Work on lightness only so colours (e.g. rust, colour defects) are preserved.
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    if method == "clahe":
        l = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8)).apply(l)
    else:  # equalize
        l = cv2.equalizeHist(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def sharpen(img: np.ndarray) -> np.ndarray:
    blurred = cv2.GaussianBlur(img, (0, 0), 2.0)
    return cv2.addWeighted(img, 1.6, blurred, -0.6, 0)  # unsharp mask


def run_pipeline(img: np.ndarray, cfg: PipelineConfig) -> list[tuple[str, np.ndarray]]:
    """Returns every intermediate stage so the UI can show the pipeline step by step."""
    cfg.validate()
    stages = [("original", img)]
    cur = resize_longest(img, cfg.resize)
    if cur is not img:
        stages.append(("resized", cur))
    if cfg.denoise != "none":
        cur = denoise(cur, cfg.denoise)
        stages.append((f"denoised ({cfg.denoise})", cur))
    if cfg.enhance != "none":
        cur = enhance(cur, cfg.enhance, cfg.clahe_clip, cfg.gamma)
        stages.append((f"enhanced ({cfg.enhance})", cur))
    if cfg.sharpen:
        cur = sharpen(cur)
        stages.append(("sharpened", cur))
    edges = cv2.Canny(cv2.cvtColor(cur, cv2.COLOR_BGR2GRAY), 60, 160)
    stages.append(("edge map", cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)))
    return stages


# ---------- feature extraction ----------

def estimate_noise(gray: np.ndarray) -> float:
    """Immerkær's fast noise-sigma estimate (Laplacian-difference operator)."""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    conv = cv2.filter2D(gray.astype(np.float64), -1, kernel)
    return float(np.sum(np.abs(conv[1:-1, 1:-1])) * np.sqrt(0.5 * np.pi) / (6 * (w - 2) * (h - 2)))


def extract_features(img: np.ndarray) -> dict:
    """Compact, interpretable descriptors of an image (computed at 512px for consistency)."""
    img = resize_longest(img, 512)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).ravel()
    p = hist / max(hist.sum(), 1)
    entropy = float(-(p[p > 0] * np.log2(p[p > 0])).sum())

    edges = cv2.Canny(gray, 60, 160)
    b, g, r = [c.astype(np.float64) for c in cv2.split(img)]
    rg, yb = np.abs(r - g), np.abs(0.5 * (r + g) - b)
    colorfulness = float(np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2))

    # Texture: gradient energy and local-variance uniformity
    gx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad = np.hypot(gx, gy)

    return {
        "brightness": round(float(gray.mean()), 2),
        "contrast": round(float(gray.std()), 2),
        "sharpness": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "noise_sigma": round(estimate_noise(gray), 3),
        "entropy": round(entropy, 3),
        "edge_density": round(float((edges > 0).mean()), 4),
        "gradient_mean": round(float(grad.mean()), 2),
        "colorfulness": round(colorfulness, 2),
        "dynamic_range": int(np.percentile(gray, 99) - np.percentile(gray, 1)),
        "histogram16": [round(float(x), 4) for x in p.reshape(16, 16).sum(axis=1)],
    }


FEATURE_LABELS = {
    "brightness": "Brightness",
    "contrast": "Contrast",
    "sharpness": "Sharpness",
    "noise_sigma": "Noise σ",
    "entropy": "Entropy (bits)",
    "edge_density": "Edge density",
    "gradient_mean": "Gradient energy",
    "colorfulness": "Colourfulness",
    "dynamic_range": "Dynamic range",
}


def config_dict(cfg: PipelineConfig) -> dict:
    return asdict(cfg)
