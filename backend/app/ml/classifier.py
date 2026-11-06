"""Defect type classification (Module 5).

Given an image the detector has flagged, decide *which* defect it is (crack, scratch,
contamination, …) and how sure we are.

Descriptor (reuses the PatchCore backbone, so no extra network is needed):
    • mean of the K most anomalous patch features  → what the defect itself looks like
    • mean of all patch features                   → global context (helps logical defects
                                                      like swapped cables or wrong pill type)
    • anomaly statistics (max / top-K mean / share of anomalous patches)
Classifier: multinomial logistic regression with L2 regularisation (softmax), trained
with L-BFGS in PyTorch. Small, fast, calibrated probabilities → used as type confidence.

Evaluation: stratified k-fold cross-validation, so every reported number comes from
images the classifier did not train on.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

TOP_K = 16


@torch.inference_mode()
def describe(model, images: list[np.ndarray]) -> np.ndarray:
    return describe_scored(model, *model.score_patches(images))


@torch.inference_mode()
def describe_scored(model, feats: torch.Tensor, dists: torch.Tensor) -> np.ndarray:
    """Descriptor from already-computed PatchCore features [N,P,C] and distances [N,P]."""
    k = min(TOP_K, dists.shape[1])
    top_d, top_i = dists.topk(k, dim=1)
    top_feats = torch.gather(feats, 1, top_i.unsqueeze(-1).expand(-1, -1, feats.shape[-1])).mean(dim=1)
    glob = feats.mean(dim=1)
    thr = model.image_threshold or float(dists.max())
    stats = torch.stack([dists.max(dim=1).values / thr, top_d.mean(dim=1) / thr,
                         (dists > model.pixel_threshold).float().mean(dim=1)], dim=1)
    return torch.cat([top_feats, glob, stats], dim=1).numpy().astype(np.float32)


class SoftmaxClassifier:
    def __init__(self, classes: list[str], l2: float = 1e-2):
        self.classes = list(classes)
        self.l2 = l2
        self.W = self.b = self.mean = self.std = None

    def fit(self, X: np.ndarray, y: np.ndarray, iters: int = 200) -> "SoftmaxClassifier":
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        Xt = torch.from_numpy((X - self.mean) / self.std)
        yt = torch.from_numpy(y.astype(np.int64))
        C = len(self.classes)
        W = torch.zeros(X.shape[1], C, requires_grad=True)
        b = torch.zeros(C, requires_grad=True)
        if C > 1:
            opt = torch.optim.LBFGS([W, b], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")

            def closure():
                opt.zero_grad()
                loss = F.cross_entropy(Xt @ W + b, yt) + self.l2 * (W ** 2).sum()
                loss.backward()
                return loss

            with torch.enable_grad():
                opt.step(closure)
        self.W, self.b = W.detach(), b.detach()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if len(self.classes) == 1:
            return np.ones((len(X), 1), np.float32)
        Xt = torch.from_numpy(((X - self.mean) / self.std).astype(np.float32))
        return torch.softmax(Xt @ self.W + self.b, dim=1).numpy()

    def state(self) -> dict:
        return {"classes": self.classes, "l2": self.l2, "W": self.W, "b": self.b,
                "mean": self.mean, "std": self.std}

    @classmethod
    def from_state(cls, s: dict) -> "SoftmaxClassifier":
        c = cls(s["classes"], s["l2"])
        c.W, c.b, c.mean, c.std = s["W"], s["b"], s["mean"], s["std"]
        c.area_calibration = s.get("area_calibration")  # severity size calibration (see ml.service)
        return c


def stratified_folds(y: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    fold = np.empty(len(y), dtype=int)
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % k
    return fold


def cross_validate(X: np.ndarray, y: np.ndarray, classes: list[str], k: int = 5) -> dict:
    """Out-of-fold predictions → accuracy, macro-F1, per-class precision/recall, confusion matrix."""
    C = len(classes)
    k = max(2, min(k, int(np.bincount(y, minlength=C).min()) if C > 1 else 2))
    folds = stratified_folds(y, k)
    proba = np.zeros((len(y), C), np.float32)
    for f in range(k):
        tr, te = folds != f, folds == f
        if C == 1:
            proba[te] = 1.0
            continue
        clf = SoftmaxClassifier(classes).fit(X[tr], y[tr])
        proba[te] = clf.predict_proba(X[te])
    pred = proba.argmax(axis=1)
    conf = np.zeros((C, C), int)
    for t, p in zip(y, pred):
        conf[t, p] += 1
    per_class, f1s = {}, []
    for i, c in enumerate(classes):
        tp = conf[i, i]
        prec = tp / conf[:, i].sum() if conf[:, i].sum() else 0.0
        rec = tp / conf[i].sum() if conf[i].sum() else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        per_class[c] = {"n": int(conf[i].sum()), "precision": round(float(prec), 4),
                        "recall": round(float(rec), 4), "f1": round(float(f1), 4)}
    top_p = proba.max(axis=1)
    correct = pred == y
    return {
        "folds": k,
        "accuracy": round(float(correct.mean()), 4),
        "macro_f1": round(float(np.mean(f1s)), 4),
        "per_class": per_class,
        "confusion": conf.tolist(),
        "mean_confidence_correct": round(float(top_p[correct].mean()), 4) if correct.any() else None,
        "mean_confidence_wrong": round(float(top_p[~correct].mean()), 4) if (~correct).any() else None,
        # How often a confident prediction (≥ 0.7) is right — supports the < 70 → manual review rule
        "accuracy_when_confident": round(float(correct[top_p >= 0.7].mean()), 4) if (top_p >= 0.7).any() else None,
        "share_confident": round(float((top_p >= 0.7).mean()), 4),
    }
