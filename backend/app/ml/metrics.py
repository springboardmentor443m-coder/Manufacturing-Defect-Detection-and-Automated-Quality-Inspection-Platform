"""Evaluation metrics implemented with NumPy only (no scikit-learn dependency)."""

import numpy as np


def _average_ranks(scores: np.ndarray) -> np.ndarray:
    _, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    cumulative = np.cumsum(counts)
    return (cumulative - (counts - 1) / 2.0)[inverse]  # tied scores share their mean rank


def auroc(labels, scores) -> float | None:
    """Area under the ROC curve via the Mann–Whitney U statistic. None if only one class."""
    y = np.asarray(labels).astype(bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = _average_ranks(s)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(labels, scores) -> float | None:
    """Area under the precision–recall curve (step-wise, like sklearn's average_precision_score)."""
    y = np.asarray(labels).astype(bool).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    if y.sum() == 0:
        return None
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    # Evaluate only at distinct score thresholds
    distinct = np.where(np.diff(s))[0]
    idx = np.r_[distinct, len(s) - 1]
    tp = np.cumsum(y)[idx]
    fp = (idx + 1) - tp
    precision = tp / (tp + fp)
    recall = tp / y.sum()
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def classification_report(labels, predictions) -> dict:
    y = np.asarray(labels).astype(bool)
    p = np.asarray(predictions).astype(bool)
    tp, fp = int((y & p).sum()), int((~y & p).sum())
    tn, fn = int((~y & ~p).sum()), int((y & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "accuracy": (tp + tn) / max(len(y), 1),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "false_positive_rate": fp / (fp + tn) if fp + tn else 0.0,
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
    }


def best_f1_threshold(labels, scores) -> tuple[float, float]:
    """Threshold maximising F1 — reported for reference only (it peeks at test labels)."""
    y = np.asarray(labels).astype(bool)
    s = np.asarray(scores, dtype=np.float64)
    best = (0.0, float(s.max()) if len(s) else 0.0)
    for t in np.unique(s):
        f1 = classification_report(y, s >= t)["f1"]
        if f1 > best[0]:
            best = (f1, float(t))
    return best
