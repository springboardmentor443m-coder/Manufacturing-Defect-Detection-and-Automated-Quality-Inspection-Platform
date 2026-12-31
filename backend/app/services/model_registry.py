from pathlib import Path
from app.core.config import settings

CATEGORIES = ['bottle', 'metal_nut', 'hazelnut', 'carpet', 'toothbrush', 'leather', 'wood']


def registry():
    # Imported lazily to keep classifier discovery decoupled from the category
    # list defined here.
    from app.services.classifier import classifier_metadata
    meta = classifier_metadata()
    classifier_ok = bool(meta.get('available'))
    counts = meta.get('category_counts') or {}
    out = []
    for cat in CATEGORIES:
        p = Path(settings.patchcore_root) / cat
        u = Path(settings.unet_root) / cat
        out.append({
            'category': cat,
            'patchcore_available': (p / 'memory_bank.npy').exists(),
            'unet_available': any(u.glob('*.pth')) or any(u.glob('*.pt')),
            'classifier_available': bool(classifier_ok and counts.get(cat, 0) > 0),
            'classifier_classes': int(counts.get(cat, 0)) if classifier_ok else 0,
        })
    return out
