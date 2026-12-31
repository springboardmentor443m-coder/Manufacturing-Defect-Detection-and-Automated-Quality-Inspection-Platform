from fastapi import APIRouter, Depends, UploadFile, File, Form, HTTPException
from starlette.concurrency import run_in_threadpool
from sqlalchemy.orm import Session
from pathlib import Path
from PIL import Image, UnidentifiedImageError
import uuid, time, io
import numpy as np
from app.db.database import get_db
from app.models.entities import Inspection, User
from app.core.security import current_user
from app.core.config import settings
from app.services.model_registry import CATEGORIES
from app.services.inference import (
    predict, ModelUnavailable, patchcore_mask, unet_residual_mask,
    UNET_RESIDUAL_CATEGORIES, UNET_PRIMARY_RESIDUAL_CATEGORIES,
)
from app.services.classifier import classify_defect
from app.services.quality import assess, assess_mask, mask_confidence, anomaly_confidence
from app.services.artifacts import save_artifacts

router = APIRouter(prefix='/inspections', tags=['Inspections'])


def _model_label(name):
    return {'unet': 'U-Net', 'patchcore': 'PatchCore', 'classifier': 'Defect Classification'}.get(name, name)


def _label_parts(label):
    if not label:
        return None, None, False
    text = str(label)
    for category in sorted(CATEGORIES, key=len, reverse=True):
        prefix = category + '_'
        if text.startswith(prefix):
            defect = text[len(prefix):]
            return category, defect, defect == 'good'
    return None, text, False


def _classifier_info(x, extra=None):
    extra = extra or {}
    confidence = float(x.anomaly_score or 0)
    threshold = float(extra.get('confidence_threshold', settings.classifier_confidence_threshold))
    label = x.defect_type
    parsed_category, parsed_defect, parsed_normal = _label_parts(label)
    predicted_category = extra.get('predicted_category') or parsed_category
    candidate_label = extra.get('candidate_label') or label
    uncertain = bool(extra['uncertain']) if 'uncertain' in extra else label is None
    category_match = bool(extra['category_match']) if 'category_match' in extra else (
        predicted_category == x.category if candidate_label else True
    )
    is_normal = bool(extra['is_normal']) if extra.get('is_normal') is not None else (parsed_normal if label else None)
    defect_name = extra.get('defect_name') or parsed_defect
    top_k = extra.get('top_k')
    if top_k is None:
        top_k = [{
            'label': label,
            'category': predicted_category,
            'defect': defect_name,
            'is_normal': parsed_normal,
            'probability': round(confidence, 6),
        }] if label else []
    result = 'Normal' if (label and is_normal and x.decision == 'pass' and predicted_category == x.category) else 'Defective'
    if extra.get('note'):
        note = extra['note']
    elif uncertain:
        note = (f'No semantic defect label assigned: classifier confidence {confidence:.3f} is below the '
                f'{threshold:.2f} threshold or output is uncertain. Manual review required.')
    elif not category_match:
        note = (f'Classifier predicted "{candidate_label}" (category {predicted_category}) but the selected '
                f'category is "{x.category}". Manual review required before using this label.')
    elif is_normal:
        note = f'ResNet18 classifier predicted "{label}" with confidence {confidence:.3f} (softmax probability). Classified as normal.'
    else:
        note = (f'ResNet18 classifier predicted "{label}" with confidence {confidence:.3f} (softmax probability). '
                'Defect class predicted; manual review required.')
    return {
        'class_label': label,
        'candidate_label': candidate_label,
        'predicted_category': predicted_category,
        'defect_name': defect_name,
        'is_normal': is_normal,
        'confidence': confidence,
        'confidence_threshold': threshold,
        'uncertain': uncertain,
        'category_match': category_match,
        'top_k': top_k,
        'note': note,
        'result': result,
    }


@router.post('')
async def create_inspection(category: str = Form(''), model_name: str = Form('patchcore'), threshold: float = Form(.4), file: UploadFile = File(...), db: Session = Depends(get_db), user: User = Depends(current_user)):
    if model_name not in ('patchcore', 'unet', 'classifier'):
        raise HTTPException(400, 'Select PatchCore, U-Net or Defect Classification')
    if model_name != 'classifier' and category not in CATEGORIES:
        raise HTTPException(400, 'Unsupported product category')
    data = await file.read()
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(413, 'Image exceeds upload size limit')
    try:
        im = Image.open(io.BytesIO(data)); im.verify()
    except (UnidentifiedImageError, Exception):
        raise HTTPException(400, 'Uploaded file is not a valid image')
    ext = Path(file.filename or 'image.png').suffix.lower()
    if ext not in ('.png', '.jpg', '.jpeg', '.bmp', '.webp'):
        raise HTTPException(400, 'Unsupported image format')
    folder = Path(settings.upload_dir); folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{uuid.uuid4().hex}{ext}'; path.write_bytes(data)
    start = time.perf_counter()

    try:
        if model_name == 'classifier':
            # The classifier is a global 34-class model; category is part of
            # its label taxonomy, so it is predicted from the image rather than
            # selected by the operator.
            info = await run_in_threadpool(classify_defect, path, None)
            predicted_category = info.get('predicted_category')
            row_category = predicted_category if info.get('class_label') and predicted_category in CATEGORIES else 'unknown'
            row = Inspection(
                user_id=user.id, category=row_category, model_name=model_name, model_version=info['version'],
                filename=file.filename or path.name, original_path=str(path),
                anomaly_score=float(info['confidence']), defect_area_percent=0.0,
                severity_score=0.0, severity='not_applicable', decision=info['decision'],
                defect_type=info['class_label'], latency_ms=(time.perf_counter() - start) * 1000,
            )
            db.add(row); db.commit(); db.refresh(row)
            return serialize(row, [], info['note'], extra=info)

        score_map, score, version = await run_in_threadpool(predict, path, category, model_name)
    except ModelUnavailable as e:
        path.unlink(missing_ok=True); raise HTTPException(503, str(e))
    except Exception as e:
        path.unlink(missing_ok=True); raise HTTPException(500, f'Inference failed: {type(e).__name__}: {e}')

    # Scores are model outputs, not calibrated probabilities. Thresholds must be validated per category/model.
    secondary_note = ''
    if model_name == 'patchcore':
        raw_mask, top_mean, pc_threshold, is_defect = patchcore_mask(score_map, category)
        model_score = top_mean
        conf = anomaly_confidence(top_mean, pc_threshold)
        # A sub-threshold PatchCore score can still miss subtle localized defects.
        # Confirm pass decisions with the normal-reference U-Net residual check.
        if not is_defect and category in UNET_RESIDUAL_CATEGORIES:
            try:
                prob_map, _, _ = await run_in_threadpool(predict, path, category, 'unet')
                resid_mask, resid_score, resid_threshold, resid_defect = unet_residual_mask(prob_map, category)
                if resid_defect:
                    raw_mask = np.maximum(raw_mask, resid_mask)
                    is_defect = True
                    secondary_note = (f' U-Net normal-reference residual verification flagged the image '
                                      f'(residual score {resid_score:.4f}, operating threshold {resid_threshold:.4f}).')
            except Exception:
                pass
        mask, pct, sev_score, severity, decision, regions = assess_mask(raw_mask, confidence_score=conf)
        score_note = (f'Raw model score; not a calibrated probability. PatchCore image anomaly score (interior top-1% mean): '
                      f'{top_mean:.4f} (operating threshold {pc_threshold:.2f}; confidence proxy {conf:.0f}%).' + secondary_note)
    else:
        model_score = float(score)
        conf = mask_confidence(score_map, threshold)
        if category in UNET_PRIMARY_RESIDUAL_CATEGORIES:
            raw_mask = (np.asarray(score_map, dtype='float32') >= float(threshold)).astype('uint8')
            resid_mask, resid_score, resid_threshold, resid_defect = unet_residual_mask(score_map, category)
            raw_mask = np.maximum(raw_mask, resid_mask)
            mask, pct, sev_score, severity, decision, regions = assess_mask(raw_mask, confidence_score=conf)
            # If neither raw probability nor residual calibration finds a region,
            # let PatchCore cross-check so subtle defects are not reported Normal.
            if pct == 0:
                try:
                    pc_map, _, _ = await run_in_threadpool(predict, path, category, 'patchcore')
                    pc_mask, pc_top, pc_thr, pc_is_defect = patchcore_mask(pc_map, category)
                    if pc_is_defect:
                        raw_mask = np.maximum(raw_mask, pc_mask)
                        pc_conf = anomaly_confidence(pc_top, pc_thr)
                        conf = max(conf, pc_conf)
                        mask, pct, sev_score, severity, decision, regions = assess_mask(raw_mask, confidence_score=conf)
                        secondary_note = (f' PatchCore cross-check confirmed the anomaly '
                                          f'(anomaly score {pc_top:.4f}, operating threshold {pc_thr:.2f}).')
                except Exception:
                    pass
            resid_text = ('n/a' if resid_score is None else f'{resid_score:.4f} (operating threshold {resid_threshold:.4f})')
            score_note = (f'Raw model score; not a calibrated probability. U-Net max defect probability: {model_score:.4f}, '
                          f'threshold: {threshold:.2f}, mask confidence proxy: {conf:.0f}%; '
                          f'normal-reference residual score: {resid_text}.' + secondary_note)
        else:
            mask, pct, sev_score, severity, decision, regions = assess(score_map, threshold, confidence_score=conf)
            score_note = (f'Raw model score; not a calibrated probability. U-Net max defect probability: {model_score:.4f}, '
                          f'threshold: {threshold:.2f}, mask confidence proxy: {conf:.0f}%.')

    row = Inspection(
        user_id=user.id, category=category, model_name=model_name, model_version=version,
        filename=file.filename or path.name, original_path=str(path), anomaly_score=float(model_score),
        defect_area_percent=float(pct), severity_score=float(sev_score), severity=severity,
        decision=decision, latency_ms=(time.perf_counter() - start) * 1000,
    )
    db.add(row); db.commit(); db.refresh(row)
    arts = await run_in_threadpool(save_artifacts, path, score_map, mask, row.id)
    row.heatmap_path = arts['heatmap']; row.mask_path = arts['mask']; row.overlay_path = arts['overlay']
    db.commit()
    return serialize(row, regions, score_note)


def serialize(x, regions=None, score_note=None, extra=None):
    model_label = _model_label(x.model_name)
    artifacts = {}
    for key, route, path in (
        ('original', 'image', x.original_path),
        ('mask', 'mask', x.mask_path),
        ('heatmap', 'heatmap', x.heatmap_path),
        ('overlay', 'overlay', x.overlay_path),
    ):
        if path and Path(path).is_file():
            artifacts[key] = f'/inspections/{x.id}/{route}'

    if x.model_name == 'classifier':
        info = _classifier_info(x, extra)
        result = info['result']
        payload = {
            'id': x.id, 'category': x.category, 'model': model_label, 'model_id': x.model_name,
            'model_version': x.model_version, 'filename': x.filename,
            'inspection_result': result, 'decision': result, 'qc_decision': x.decision,
            'anomaly_score': float(info['confidence']),
            'score_note': score_note or info['note'],
            'defect_area_percent': None, 'severity_score': None, 'severity': None,
            'defect_type': x.defect_type, 'latency_ms': x.latency_ms,
            'created_at': x.created_at.isoformat(), 'regions': [],
            'artifacts': artifacts,
            'classification': {k: v for k, v in info.items() if k != 'result'},
        }
        return payload

    result = 'Defective' if x.defect_area_percent > 0 else 'Normal'
    return {
        'id': x.id, 'category': x.category, 'model': model_label, 'model_id': x.model_name,
        'model_version': x.model_version, 'filename': x.filename,
        'inspection_result': result, 'decision': result, 'qc_decision': x.decision,
        'anomaly_score': x.anomaly_score,
        'score_note': score_note or 'Raw model score; not a calibrated probability.',
        'defect_area_percent': x.defect_area_percent, 'severity_score': x.severity_score,
        'severity': x.severity, 'defect_type': x.defect_type, 'latency_ms': x.latency_ms,
        'created_at': x.created_at.isoformat(), 'regions': regions or [], 'artifacts': artifacts,
    }


@router.get('')
def history(limit: int = 100, db: Session = Depends(get_db), u: User = Depends(current_user)):
    q = db.query(Inspection).filter(Inspection.user_id == u.id).order_by(Inspection.created_at.desc()).limit(min(limit, 500)).all()
    return [serialize(x) for x in q]


@router.get('/{inspection_id}')
def detail(inspection_id: int, db: Session = Depends(get_db), u: User = Depends(current_user)):
    x = db.query(Inspection).filter_by(id=inspection_id, user_id=u.id).first()
    if not x:
        raise HTTPException(404, 'Inspection not found')
    return serialize(x)


@router.get('/{inspection_id}/{kind}')
def artifact(inspection_id: int, kind: str, db: Session = Depends(get_db), u: User = Depends(current_user)):
    from fastapi.responses import FileResponse
    x = db.query(Inspection).filter_by(id=inspection_id, user_id=u.id).first()
    if not x:
        raise HTTPException(404, 'Inspection not found')
    p = {'image': x.original_path, 'heatmap': x.heatmap_path, 'mask': x.mask_path, 'overlay': x.overlay_path}.get(kind)
    if not p or not Path(p).is_file():
        raise HTTPException(404, 'Artifact not found')
    return FileResponse(p)
