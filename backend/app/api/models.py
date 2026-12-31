from fastapi import APIRouter
from app.services.model_registry import registry
from app.services.classifier import classifier_status

router = APIRouter(prefix='/models', tags=['Models'])


@router.get('')
def models():
    categories = registry()
    classifier = classifier_status()
    available = ['patchcore', 'unet'] + (['classifier'] if classifier['available'] else [])
    notes = [
        'PatchCore, U-Net and the ResNet18 defect classifier are independent inference paths.',
        'Classifier predictions come from the checkpoint label map embedded in the trained ResNet18 model; low-confidence predictions are returned as manual review without a semantic defect label.',
        'Model output scores require category-specific validation thresholds.',
    ]
    return {
        'categories': categories,
        'available_model_types': available,
        'classifier': classifier,
        'notes': notes,
    }
