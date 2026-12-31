from pathlib import Path
import json
import threading
import numpy as np
from PIL import Image
from app.core.config import settings

# ResNet18 expects ImageNet statistics. The trained checkpoint's label map is
# stored in `class_to_idx`, so the classifier does not rely on a hand-written
# semantic label guess. An optional labels JSON can be used for checkpoints
# that do not embed a map.
_IMAGENET_MEAN = [0.485, 0.456, 0.406]
_IMAGENET_STD = [0.229, 0.224, 0.225]
_CLASSIFIER_LOCK = threading.Lock()
_CLASSIFIER_METADATA = {}
_CLASSIFIER_MODELS = {}


class ClassifierUnavailable(RuntimeError):
    pass


def _checkpoint_files():
    folder = Path(settings.classifier_root)
    if not folder.is_dir():
        return []
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in ('.pth', '.pt')]
    # Prefer a named best/final checkpoint, matching the rest of the project.
    return sorted(files, key=lambda p: (('best' not in p.name.lower() and 'final' not in p.name.lower()), p.name))


def _load_json_labels(path):
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except Exception:
        return None
    if isinstance(data, list):
        labels = [str(x) for x in data]
    elif isinstance(data, dict):
        if isinstance(data.get('labels'), list):
            labels = [str(x) for x in data['labels']]
        elif isinstance(data.get('classes'), list):
            labels = [str(x) for x in data['classes']]
        elif isinstance(data.get('class_to_idx'), dict):
            pairs = sorted((int(v), str(k)) for k, v in data['class_to_idx'].items())
            labels = [name for _, name in pairs]
        else:
            pairs = sorted((int(v), str(k)) for k, v in data.items() if isinstance(v, (int, float)))
            labels = [name for _, name in pairs]
    else:
        return None
    return labels or None


def _sidecar_labels(checkpoint_path):
    folder = checkpoint_path.parent
    candidates = [checkpoint_path.with_suffix('.json'), folder / 'label_map.json', folder / 'labels.json', folder / 'classes.json']
    for path in candidates:
        if path.is_file():
            labels = _load_json_labels(path)
            if labels:
                return labels, str(path)
    return None, None


def _extract_labels(checkpoint, checkpoint_path):
    raw_map = checkpoint.get('class_to_idx') if isinstance(checkpoint, dict) else None
    if isinstance(raw_map, dict) and raw_map:
        pairs = sorted((int(index), str(name)) for name, index in raw_map.items())
        if [index for index, _ in pairs] == list(range(len(pairs))):
            return [name for _, name in pairs], 'checkpoint:class_to_idx'
    raw_labels = checkpoint.get('labels') or checkpoint.get('classes') if isinstance(checkpoint, dict) else None
    if isinstance(raw_labels, list) and raw_labels:
        return [str(name) for name in raw_labels], 'checkpoint:labels'
    return _sidecar_labels(checkpoint_path)


def _split_label(label, categories):
    text = str(label)
    for cat in sorted(categories, key=len, reverse=True):
        prefix = cat + '_'
        if text.startswith(prefix):
            defect = text[len(prefix):]
            return cat, defect, defect == 'good'
    # Unknown taxonomy: keep the label but do not claim it belongs to a category.
    return None, text, False


def classifier_metadata():
    """Return cached classifier metadata from the newest artifact set.

    Discovery is based on files in `trained_models/classifier`: a `.pth`/`.pt`
    checkpoint and a label map embedded in the checkpoint (preferred) or a
    sidecar JSON. Invalid/incompatible checkpoints make the classifier
    unavailable rather than returning fabricated labels.
    """
    import torch
    from app.services.model_registry import CATEGORIES

    files = _checkpoint_files()
    if not files:
        return {
            'available': False,
            'checkpoint_path': None,
            'checkpoint_name': None,
            'labels': [],
            'num_classes': 0,
            'classes_by_category': {cat: [] for cat in CATEGORIES},
            'category_counts': {cat: 0 for cat in CATEGORIES},
            'label_source': None,
            'confidence_threshold': float(settings.classifier_confidence_threshold),
            'error': 'Classifier checkpoint missing: place a .pth or .pt file under trained_models/classifier.',
        }

    ckpt = files[0]
    stat = ckpt.stat()
    key = (str(ckpt.resolve()), stat.st_mtime_ns, stat.st_size)
    with _CLASSIFIER_LOCK:
        cached = _CLASSIFIER_METADATA.get(key)
        if cached is not None:
            return cached

    try:
        raw = torch.load(ckpt, map_location='cpu', weights_only=False)
        state = raw.get('model_state_dict') or raw.get('state_dict') or raw if isinstance(raw, dict) else raw
        if not isinstance(state, dict) or not state:
            raise ValueError('checkpoint does not contain a model state dict')
        state = {str(k).removeprefix('module.'): v for k, v in state.items()}
        if 'fc.weight' not in state:
            raise ValueError('checkpoint is not a ResNet18 classifier (missing fc.weight)')
        output_dim = int(state['fc.weight'].shape[0])
        labels, source = _extract_labels(raw, ckpt)
        if not labels:
            raise ValueError('label map missing from checkpoint; add class_to_idx or a labels JSON file')
        if len(labels) != output_dim:
            raise ValueError(f'label count ({len(labels)}) does not match classifier output size ({output_dim})')
        if len(set(labels)) != len(labels):
            raise ValueError('label map contains duplicate class names')
        classes_by_category = {cat: [] for cat in CATEGORIES}
        label_info = []
        for idx, label in enumerate(labels):
            category, defect, is_normal = _split_label(label, CATEGORIES)
            if category in classes_by_category:
                classes_by_category[category].append(label)
            label_info.append({'label': label, 'category': category, 'defect': defect, 'is_normal': is_normal})
        meta = {
            'available': True,
            'checkpoint_path': str(ckpt),
            'checkpoint_name': ckpt.name,
            'labels': labels,
            'label_info': label_info,
            'num_classes': len(labels),
            'classes_by_category': classes_by_category,
            'category_counts': {cat: len(v) for cat, v in classes_by_category.items()},
            'label_source': source,
            'confidence_threshold': float(settings.classifier_confidence_threshold),
            'error': None,
        }
    except Exception as exc:
        meta = {
            'available': False,
            'checkpoint_path': str(ckpt),
            'checkpoint_name': ckpt.name,
            'labels': [],
            'label_info': [],
            'num_classes': 0,
            'classes_by_category': {cat: [] for cat in CATEGORIES},
            'category_counts': {cat: 0 for cat in CATEGORIES},
            'label_source': None,
            'confidence_threshold': float(settings.classifier_confidence_threshold),
            'error': f'Classifier checkpoint incompatible: {type(exc).__name__}: {exc}',
        }

    with _CLASSIFIER_LOCK:
        for old in [k for k in _CLASSIFIER_METADATA if k[0] == key[0] and k != key]:
            _CLASSIFIER_METADATA.pop(old, None)
        _CLASSIFIER_METADATA[key] = meta
    return meta


def classifier_status():
    meta = classifier_metadata()
    return {
        'available': meta['available'],
        'checkpoint_path': meta['checkpoint_path'],
        'checkpoint_name': meta['checkpoint_name'],
        'num_classes': meta['num_classes'],
        'label_source': meta['label_source'],
        'confidence_threshold': meta['confidence_threshold'],
        'categories': meta['category_counts'],
        'classes_by_category': meta['classes_by_category'],
        'error': meta['error'],
    }


def _device():
    import torch
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _classifier_model(meta, device):
    import torch
    from torchvision.models import resnet18

    ckpt = Path(meta['checkpoint_path'])
    stat = ckpt.stat()
    key = (str(ckpt.resolve()), stat.st_mtime_ns, stat.st_size, str(device))
    with _CLASSIFIER_LOCK:
        cached = _CLASSIFIER_MODELS.get(key)
        if cached is not None:
            return cached
    raw = torch.load(ckpt, map_location=device, weights_only=False)
    state = raw.get('model_state_dict') or raw.get('state_dict') or raw if isinstance(raw, dict) else raw
    state = {str(k).removeprefix('module.'): v for k, v in state.items()}
    model = resnet18(weights=None, num_classes=int(meta['num_classes'])).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    with _CLASSIFIER_LOCK:
        _CLASSIFIER_MODELS[key] = model
    return model


def classify_defect(image_path, category=None):
    """Run ResNet18 classification and return probabilities + routing metadata."""
    import torch
    from torchvision import transforms
    from app.services.inference import ModelUnavailable

    meta = classifier_metadata()
    if not meta['available']:
        raise ModelUnavailable(meta.get('error') or 'Classifier is unavailable')

    device = _device()
    model = _classifier_model(meta, device)
    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(_IMAGENET_MEAN, _IMAGENET_STD),
    ])
    with Image.open(image_path) as im:
        x = tf(im.convert('RGB')).unsqueeze(0).to(device)
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0].detach().cpu().numpy()

    info = meta['label_info']
    order = np.argsort(probs)[::-1]
    k = min(5, len(order))
    top_k = []
    for i in order[:k]:
        item = info[int(i)]
        top_k.append({
            'label': item['label'],
            'category': item['category'],
            'defect': item['defect'],
            'is_normal': item['is_normal'],
            'probability': round(float(probs[int(i)]), 6),
        })
    best = top_k[0]
    confidence = float(best['probability'])
    threshold = float(meta['confidence_threshold'])
    uncertain = confidence < threshold
    category_match = bool(category is None or best['category'] == category)
    candidate_label = best['label']

    if uncertain:
        class_label = None
        decision = 'manual_review'
        result = 'Defective'
        note = (f'Low-confidence classifier prediction ({candidate_label}, {confidence:.3f}) is below the '
                f'{threshold:.2f} confidence threshold. No semantic defect label was assigned; manual review required.')
    elif not category_match:
        class_label = candidate_label
        decision = 'manual_review'
        result = 'Defective'
        note = (f'Classifier predicted "{candidate_label}" (category {best["category"]}) but the selected '
                f'category is "{category}". Manual review required before using this label.')
    else:
        class_label = candidate_label
        is_normal = bool(best['is_normal'])
        decision = 'pass' if is_normal else 'manual_review'
        result = 'Normal' if is_normal else 'Defective'
        note = (f'ResNet18 classifier confidence {confidence:.3f} for "{candidate_label}" '
                f'(softmax probability; threshold {threshold:.2f}). '
                + ('Classified as normal.' if is_normal else 'Defect class predicted; manual review required.'))

    return {
        'class_label': class_label,
        'candidate_label': candidate_label,
        'predicted_category': best['category'],
        'defect_name': best['defect'],
        'is_normal': bool(best['is_normal']) if class_label else None,
        'confidence': confidence,
        'confidence_threshold': threshold,
        'uncertain': uncertain,
        'category_match': category_match,
        'top_k': top_k,
        'decision': decision,
        'inspection_result': result,
        'version': meta['checkpoint_name'],
        'note': note,
    }
