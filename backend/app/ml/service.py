"""Training, evaluation, model registry and inference for the defect detection models.

One PatchCore model per product category, stored in  models/<category>/:
    model.pt      memory bank + calibrated thresholds   (git-ignored, ~2–3 MB)
    metrics.json  evaluation on the MVTec AD test split  (committed as evidence)
"""

from __future__ import annotations

import json
import threading
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

from app.core.config import get_settings
from app.ml import metrics as M
from app.services import mvtec

MODEL_VERSION = "patchcore-r18-v1"

_cache: "OrderedDict[str, object]" = OrderedDict()
_cache_lock = threading.Lock()
_train_lock = threading.Lock()  # one training job at a time (CPU + RAM bound)
training_status: dict[str, dict] = {}


def model_dir(category: str) -> Path:
    return get_settings().models_dir / category


def read_metrics(category: str) -> dict | None:
    p = model_dir(category) / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def has_model(category: str) -> bool:
    return (model_dir(category) / "model.pt").exists()


def load_model(category: str):
    """Load (and LRU-cache) the trained model for a category, or None if not trained."""
    import torch

    from app.ml.patchcore import PatchCore

    with _cache_lock:
        if category in _cache:
            _cache.move_to_end(category)
            return _cache[category]
    path = model_dir(category) / "model.pt"
    if not path.exists():
        return None
    model = PatchCore.from_state(torch.load(path, map_location="cpu", weights_only=False))
    with _cache_lock:
        _cache[category] = model
        while len(_cache) > get_settings().max_cached_models:
            _cache.popitem(last=False)
    return model


def _read_resized(path: Path, size: int) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def train_category(category: str, progress=None) -> dict:
    """Train on MVTec train/good, calibrate on held-out good images, evaluate on the test split."""
    import torch

    from app.ml.patchcore import PatchCore

    s = get_settings()
    report = progress or (lambda *_: None)
    t_start = time.perf_counter()
    size = s.model_image_size

    train = [x.path for x in mvtec.list_samples(category, "train")]
    rng = np.random.default_rng(0)
    rng.shuffle(train)
    n_hold = max(3, int(len(train) * s.heldout_fraction))
    heldout_paths, fit_paths = train[:n_hold], train[n_hold:]

    report(0.02, f"loading {len(fit_paths)} training images")
    model = PatchCore(size, s.backbone_pretrained)
    fit_info = model.fit((_read_resized(p, size) for p in fit_paths), s.coreset_ratio, s.max_train_patches,
                         progress=lambda f, msg: report(0.05 + f * 0.6, msg))

    report(0.68, f"calibrating thresholds on {len(heldout_paths)} held-out good images")
    calib = model.calibrate([_read_resized(p, size) for p in heldout_paths])

    # ---------- evaluation on the full test split ----------
    test = mvtec.list_samples(category, "test")
    labels, scores, types = [], [], []
    pix_labels, pix_scores = [], []
    t_infer = 0.0
    for i in range(0, len(test), 8):
        chunk = test[i : i + 8]
        imgs = [_read_resized(x.path, size) for x in chunk]
        t0 = time.perf_counter()
        sc, maps = model.anomaly_maps(imgs)
        t_infer += time.perf_counter() - t0
        for sample, score, amap in zip(chunk, sc, maps):
            labels.append(sample.label != "good")
            scores.append(float(score))
            types.append(sample.label)
            if sample.mask_path is not None:
                mask = cv2.imread(str(sample.mask_path), cv2.IMREAD_GRAYSCALE)
                mask = cv2.resize(mask, (64, 64), interpolation=cv2.INTER_NEAREST) > 127
            else:
                mask = np.zeros((64, 64), bool)
            pix_labels.append(mask.ravel())
            pix_scores.append(cv2.resize(amap, (64, 64), interpolation=cv2.INTER_AREA).ravel())
        report(0.72 + 0.25 * min(1.0, (i + 8) / len(test)), f"evaluating on test split ({min(i + 8, len(test))}/{len(test)})")

    labels_a, scores_a = np.array(labels), np.array(scores)
    preds = scores_a >= model.image_threshold
    cls = M.classification_report(labels_a, preds)
    best_f1, best_thr = M.best_f1_threshold(labels_a, scores_a)
    per_type = {}
    for t in sorted(set(types)):
        sel = np.array([x == t for x in types])
        per_type[t] = {"n": int(sel.sum()), "detected": int(preds[sel].sum()),
                       "rate": round(float(preds[sel].mean()), 4)}

    metrics = {
        "category": category,
        "model_version": MODEL_VERSION,
        "backbone": "resnet18-imagenet" if s.backbone_pretrained else "resnet18-random",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "image_size": size,
        "n_train": len(fit_paths),
        "n_heldout": len(heldout_paths),
        "n_test": len(test),
        "n_test_defective": int(labels_a.sum()),
        **fit_info,
        "image_threshold": round(model.image_threshold, 5),
        "pixel_threshold": round(model.pixel_threshold, 5),
        "image_auroc": _r(M.auroc(labels_a, scores_a)),
        "pixel_auroc": _r(M.auroc(np.concatenate(pix_labels), np.concatenate(pix_scores))),
        "average_precision": _r(M.average_precision(labels_a, scores_a)),
        **{k: _r(v) for k, v in cls.items() if k != "confusion"},
        "confusion": cls["confusion"],
        "oracle_best_f1": _r(best_f1),
        "oracle_best_threshold": _r(best_thr),
        "per_defect_type": per_type,
        "ms_per_image": round(t_infer / max(len(test), 1) * 1000, 1),
        "train_seconds": round(time.perf_counter() - t_start, 1),
        "score_distribution": {
            "good": [round(float(x), 4) for x, y in zip(scores, labels) if not y],
            "defective": [round(float(x), 4) for x, y in zip(scores, labels) if y],
            "heldout_good": calib["heldout_scores"],
        },
    }

    out = model_dir(category)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state(), out / "model.pt")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with _cache_lock:
        _cache.pop(category, None)
    report(1.0, "done")
    return metrics


CLASSIFIER_VERSION = "softmax-topk-r18-v1"
_clf_cache: dict[str, object] = {}


def has_classifier(category: str) -> bool:
    return (model_dir(category) / "classifier.pt").exists()


def read_classifier_metrics(category: str) -> dict | None:
    p = model_dir(category) / "classifier_metrics.json"
    return json.loads(p.read_text()) if p.exists() else None


def load_classifier(category: str):
    import torch

    from app.ml.classifier import SoftmaxClassifier

    if category in _clf_cache:
        return _clf_cache[category]
    path = model_dir(category) / "classifier.pt"
    if not path.exists():
        return None
    clf = SoftmaxClassifier.from_state(torch.load(path, map_location="cpu", weights_only=False))
    _clf_cache[category] = clf
    return clf


def classify(category: str, model, img: np.ndarray, scored=None) -> dict | None:
    """Defect type + probabilities for one (flagged) image, or None if no classifier exists.

    `scored` = (features, distances) from PatchCore.predict_many — reused to skip a second
    backbone pass. Without it the image is described from scratch.
    """
    from app.ml.classifier import describe, describe_scored

    clf = load_classifier(category)
    if clf is None:
        return None
    if scored is not None:
        x = describe_scored(model, *scored)
    else:
        size = get_settings().model_image_size
        x = describe(model, [cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)])
    p = clf.predict_proba(x)[0]
    order = np.argsort(-p)
    return {
        "defect_type": clf.classes[int(order[0])],
        "probability": float(p[order[0]]),
        "top": [{"type": clf.classes[int(i)], "p": round(float(p[i]), 4)} for i in order[:3]],
    }


def fit_area_calibration(pred: np.ndarray, true: np.ndarray) -> dict:
    """Map heatmap-region area → true defect area: log(true) = a + b·log(pred).

    The PatchCore heatmap is smoothed (σ=4), so regions are systematically larger than
    the real defect. Fitted on MVTec ground-truth masks. Falls back to a pure scale
    factor (b=1, a=median log-ratio) when the log-log correlation is weak.
    """
    ok = (pred > 0) & (true > 0)
    lp, lt = np.log(pred[ok]), np.log(true[ok])
    if len(lp) < 5:
        return {"method": "identity", "a": 0.0, "b": 1.0, "n": int(len(lp))}
    corr = float(np.corrcoef(lp, lt)[0, 1]) if lp.std() > 0 and lt.std() > 0 else 0.0
    if corr >= 0.5:
        b, a = np.polyfit(lp, lt, 1)
        b = float(np.clip(b, 0.5, 1.5))
        a = float(np.median(lt - b * lp))  # robust intercept for the clipped slope
        method = "log-linear"
    else:
        b, a, method = 1.0, float(np.median(lt - lp)), "median-ratio"
    raw_err = float(np.median(np.abs(lt - lp)))
    cal_err = float(np.median(np.abs(lt - (a + b * lp))))
    return {"method": method, "a": round(a, 4), "b": round(b, 4), "n": int(len(lp)), "log_corr": round(corr, 3),
            # median |log error|: exp() of it = typical multiplicative error
            "median_factor_error_raw": round(float(np.exp(raw_err)), 2),
            "median_factor_error_calibrated": round(float(np.exp(cal_err)), 2)}


def calibrated_area(category: str, raw_area: float) -> float:
    clf = load_classifier(category)
    cal = getattr(clf, "area_calibration", None) if clf is not None else None
    if not cal or raw_area <= 0 or cal["method"] == "identity":
        return raw_area
    return float(min(1.0, np.exp(cal["a"] + cal["b"] * np.log(raw_area))))


def train_classifier(category: str, progress=None) -> dict:
    """Train the defect-type classifier on MVTec's labelled defective test images (5-fold CV metrics)."""
    import torch

    from app.ml.classifier import SoftmaxClassifier, cross_validate, describe

    report = progress or (lambda *_: None)
    model = load_model(category)
    if model is None:
        raise RuntimeError(f"Train the detector for '{category}' first")
    size = get_settings().model_image_size
    samples = [s for s in mvtec.list_samples(category, "test") if s.label != "good"]
    classes = sorted({s.label for s in samples})
    y = np.array([classes.index(s.label) for s in samples])
    t0 = time.perf_counter()
    X, pred_area, true_area = [], [], []
    for i in range(0, len(samples), 8):
        chunk = samples[i : i + 8]
        imgs = [_read_resized(s.path, size) for s in chunk]
        X.append(describe(model, imgs))
        # Severity size calibration: predicted region area vs ground-truth mask area
        for s, img in zip(chunk, imgs):
            p = model.predict(img)
            pred_area.append(sum(r["area"] for r in p.regions) if p.is_defective else 0.0)
            if s.mask_path is not None:
                true_area.append(float((cv2.imread(str(s.mask_path), cv2.IMREAD_GRAYSCALE) > 127).mean()))
            else:
                true_area.append(0.0)
        report(0.1 + 0.6 * min(1.0, (i + 8) / len(samples)), f"describing defects ({min(i + 8, len(samples))}/{len(samples)})")
    X = np.concatenate(X)
    report(0.75, "cross-validating")
    cv = cross_validate(X, y, classes)
    report(0.92, "fitting final classifier")
    clf = SoftmaxClassifier(classes).fit(X, y)
    area_cal = fit_area_calibration(np.array(pred_area), np.array(true_area))
    metrics = {"category": category, "version": CLASSIFIER_VERSION, "classes": classes,
               "n_samples": len(samples), "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "train_seconds": round(time.perf_counter() - t0, 1), "area_calibration": area_cal, **cv}
    out = model_dir(category)
    torch.save({**clf.state(), "area_calibration": area_cal}, out / "classifier.pt")
    (out / "classifier_metrics.json").write_text(json.dumps(metrics, indent=2))
    _clf_cache.pop(category, None)
    report(1.0, "done")
    return metrics


def _r(x, nd: int = 4):
    return None if x is None else round(float(x), nd)


def start_training(category: str) -> bool:
    """Run training in a background thread. Returns False if a job is already running."""
    if not _train_lock.acquire(blocking=False):
        return False

    def update(frac: float, msg: str):
        training_status[category] = {"state": "running", "progress": round(frac, 3), "message": msg,
                                     "started_at": training_status.get(category, {}).get("started_at", time.time())}

    def job():
        try:
            training_status[category] = {"state": "running", "progress": 0.0, "message": "starting", "started_at": time.time()}
            train_category(category, lambda f, m: update(f * 0.8, m))
            train_classifier(category, lambda f, m: update(0.8 + f * 0.2, f"classifier: {m}"))
            training_status[category] = {"state": "done", "progress": 1.0, "message": "model ready"}
        except Exception as exc:  # surfaced to the UI
            training_status[category] = {"state": "failed", "progress": 0.0, "message": str(exc)[:300]}
        finally:
            _train_lock.release()

    threading.Thread(target=job, name=f"train-{category}", daemon=True).start()
    return True


def is_training() -> bool:
    return _train_lock.locked()
