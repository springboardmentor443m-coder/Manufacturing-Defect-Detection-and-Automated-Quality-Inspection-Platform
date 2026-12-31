from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from io import BytesIO
from pathlib import Path
import threading
from PIL import Image, ImageOps
from app.db.database import get_db
from app.models.entities import Inspection, User
from app.core.security import current_user

router = APIRouter(prefix='/reports', tags=['Reports'])
MODEL_LABELS = {'patchcore': 'PatchCore', 'unet': 'U-Net', 'classifier': 'Defect Classification'}
# Embedded report previews. Full-resolution PNGs made each PDF 1-6 MB and took
# several seconds to compress/download; compact JPEGs keep the report readable
# while cutting size roughly 20x and generation time to a fraction of a second.
_PDF_IMAGE_MAX_SIDE = 768
_PDF_JPEG_QUALITY = 82
# Completed PDFs are immutable per inspection, so keep a few in memory for
# instant repeat downloads without unbounded growth.
_PDF_CACHE = {}
_PDF_CACHE_ORDER = []
_PDF_CACHE_LIMIT = 16
_PDF_CACHE_LOCK = threading.Lock()


def _cache_get(key):
    with _PDF_CACHE_LOCK:
        pdf = _PDF_CACHE.get(key)
        if pdf is not None:
            _PDF_CACHE_ORDER.remove(key)
            _PDF_CACHE_ORDER.append(key)
        return pdf


def _cache_put(key, pdf):
    with _PDF_CACHE_LOCK:
        if key in _PDF_CACHE:
            _PDF_CACHE_ORDER.remove(key)
        _PDF_CACHE[key] = pdf
        _PDF_CACHE_ORDER.append(key)
        while len(_PDF_CACHE_ORDER) > _PDF_CACHE_LIMIT:
            _PDF_CACHE.pop(_PDF_CACHE_ORDER.pop(0), None)


def _report_cache_key(x):
    files = []
    for raw in (x.original_path, x.overlay_path, x.heatmap_path, x.mask_path):
        p = Path(raw) if raw else None
        try:
            st = p.stat() if p else None
        except OSError:
            st = None
        files.append((str(p) if p else None, st.st_mtime_ns if st else None, st.st_size if st else None))
    return (
        x.id, x.model_name, x.model_version, x.filename, x.category,
        x.anomaly_score, x.defect_area_percent, x.severity_score, x.severity,
        x.decision, x.defect_type, x.latency_ms, x.created_at, tuple(files),
    )


def _embedded_image(path, is_mask=False):
    """Encode one report image as compact in-memory JPEG (or tiny PNG for masks)."""
    with Image.open(path) as src:
        im = ImageOps.exif_transpose(src) or src
        side = (_PDF_IMAGE_MAX_SIDE, _PDF_IMAGE_MAX_SIDE)
        if is_mask:
            im = im.convert('L')
            im.thumbnail(side, Image.Resampling.NEAREST)
            buf = BytesIO(); im.save(buf, format='PNG', optimize=True)
        else:
            im = im.convert('RGB')
            im.thumbnail(side, Image.Resampling.LANCZOS)
            buf = BytesIO(); im.save(buf, format='JPEG', quality=_PDF_JPEG_QUALITY, optimize=True)
    buf.seek(0)
    return buf


def _load_reportlab():
    # Imported lazily so a missing PDF dependency cannot stop the API (and the
    # dashboard/model endpoints) from starting. Only PDF report requests need it.
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        from reportlab.lib.utils import ImageReader
    except ModuleNotFoundError as exc:
        raise HTTPException(
            503,
            'PDF report generation needs the reportlab package in the backend Python '
            'environment. Start the backend with the project virtual environment '
            '(backend\\.venv) or run: pip install -r requirements.txt',
        ) from exc
    return A4, canvas, ImageReader


def warmup_reportlab():
    """Best-effort pre-import so the first PDF download does not wait on it."""
    try:
        _load_reportlab()
    except Exception:
        pass


def _short(value, limit=38):
    text = str(value)
    return text if len(text) <= limit else text[:limit - 3] + '...'


def _pretty(value):
    return str(value or '').replace('_', ' ').title()


def _draw_image_cell(c, path, x, top, w, h, label, image_reader=None, is_mask=False):
    c.setFillColorRGB(.16, .25, .3); c.setFont('Helvetica-Bold', 9)
    c.drawString(x, top - 11, label)
    c.setStrokeColorRGB(.85, .9, .91)
    try:
        c.setFillColorRGB(.85, .9, .91)
        c.roundRect(x, top - 14 - h, w, h, 5, stroke=1, fill=0)
    except Exception:
        c.rect(x, top - 14 - h, w, h, stroke=1, fill=0)
    if path and image_reader and Path(path).is_file():
        try:
            c.drawImage(image_reader(_embedded_image(path, is_mask=is_mask)), x + 4, top - 14 - h + 4, width=w - 8, height=h - 8, preserveAspectRatio=True, anchor='c')
            return
        except Exception:
            pass
    c.setFont('Helvetica', 8); c.setFillColorRGB(.52, .57, .6)
    c.drawCentredString(x + w / 2, top - 14 - h / 2, 'Image unavailable')


def _draw_classifier_summary(c, x, top, w, h, lines):
    c.setFillColorRGB(.16, .25, .3); c.setFont('Helvetica-Bold', 9)
    c.drawString(x, top - 11, 'Classification summary')
    c.setStrokeColorRGB(.85, .9, .91)
    try:
        c.roundRect(x, top - 14 - h, w, h, 5, stroke=1, fill=0)
    except Exception:
        c.rect(x, top - 14 - h, w, h, stroke=1, fill=0)
    y = top - 34
    for label, value, emphasis in lines:
        if y < top - 14 - h + 16:
            break
        c.setFillColorRGB(.38, .45, .49); c.setFont('Helvetica', 8)
        c.drawString(x + 12, y, label)
        y -= 13
        c.setFillColorRGB(.1, .22, .28)
        c.setFont('Helvetica-Bold' if emphasis else 'Helvetica', 10)
        for segment in _wrap(value, 38):
            c.drawString(x + 12, y, segment)
            y -= 12
        y -= 8


def _wrap(text, limit=42):
    words = str(text).split()
    lines, current = [], ''
    for word in words:
        candidate = (current + ' ' + word).strip()
        if len(candidate) <= limit:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or ['']


@router.get('/inspections/{inspection_id}.pdf')
def pdf_report(inspection_id: int, db: Session = Depends(get_db), u: User = Depends(current_user)):
    x = db.query(Inspection).filter_by(id=inspection_id, user_id=u.id).first()
    if not x:
        raise HTTPException(404, 'Inspection not found')
    headers = {'Content-Disposition': f'attachment; filename=visioninspect-{x.id}.pdf'}
    cache_key = _report_cache_key(x)
    cached = _cache_get(cache_key)
    if cached is not None:
        return StreamingResponse(BytesIO(cached), media_type='application/pdf', headers=headers)
    A4, canvas, ImageReader = _load_reportlab()
    b = BytesIO(); c = canvas.Canvas(b, pagesize=A4); page_w, page_h = A4
    c.setFillColorRGB(.09, .21, .27); c.setFont('Helvetica-Bold', 18)
    c.drawString(50, page_h - 45, 'VisionInspect AI - Inspection Report')
    c.setStrokeColorRGB(.88, .92, .93); c.line(50, page_h - 56, page_w - 50, page_h - 56)
    model_label = MODEL_LABELS.get(x.model_name, x.model_name)
    left = [('Inspection ID', f'VI-{int(x.id):05d}'), ('Date', x.created_at.isoformat()), ('Category', x.category), ('Model', model_label), ('Model version', x.model_version), ('Image', _short(x.filename, 32))]
    is_classifier = x.model_name == 'classifier'
    if is_classifier:
        label = x.defect_type
        classification = _pretty(label) if label else 'Uncertain - manual review'
        predicted_category = ''
        if label:
            for cat in ('metal_nut', 'toothbrush', 'hazelnut', 'leather', 'bottle', 'carpet', 'wood'):
                if label.startswith(cat + '_'):
                    predicted_category = _pretty(cat)
                    break
        right = [
            ('Classification', classification),
            ('Confidence', f'{x.anomaly_score:.2%}'),
            ('Predicted category', predicted_category or 'Not assigned'),
            ('QC routing', _pretty(x.decision)),
            ('Processing time', f'{x.latency_ms:.0f} ms'),
        ]
    else:
        right = [('Anomaly score', f'{x.anomaly_score:.4f}'), ('Defect area', f'{x.defect_area_percent:.2f}%'), ('Severity score', f'{x.severity_score:.2f}'), ('Severity', x.severity), ('QC decision', x.decision), ('Processing time', f'{x.latency_ms:.0f} ms')]
    meta_top = page_h - 82; line_h = 15
    for col, rows in ((50, left), (310, right)):
        for i, (k, v) in enumerate(rows):
            y = meta_top - i * line_h
            c.setFont('Helvetica-Bold', 9); c.setFillColorRGB(.35, .42, .46); c.drawString(col, y, f'{k}:')
            c.setFont('Helvetica', 9); c.setFillColorRGB(.12, .22, .28); c.drawString(col + 78, y, _short(v, 32) if col == 50 else str(v))

    margin = 50; gap = 15; cell_w = (page_w - 2 * margin - gap) / 2
    if is_classifier:
        _draw_image_cell(c, x.original_path, margin, page_h - 190, cell_w, 280, 'Original image', image_reader=ImageReader)
        label = x.defect_type
        if not label:
            note = 'Low-confidence classifier output is below the confidence threshold; manual review required.'
        elif predicted_category and predicted_category.lower() != str(x.category).lower():
            note = 'Predicted category differs from the selected category; manual review required.'
        else:
            note = 'Classifier output is a semantic class prediction, not a localized defect mask.'
        summary = [
            ('Predicted class', _pretty(label) if label else 'No label assigned (uncertain)', True),
            ('Category', _pretty(x.category) if label else 'Uncertain', False),
            ('Confidence', f'{x.anomaly_score:.2%}', False),
            ('QC routing', _pretty(x.decision), False),
            ('Note', note, False),
        ]
        _draw_classifier_summary(c, margin + cell_w + gap, page_h - 190, cell_w, 280, summary)
    else:
        cell_h = 185
        is_unet = x.model_name == 'unet'
        analysis_label = 'Segmentation overlay' if is_unet else 'PatchCore analysis'
        heat_label = 'Segmentation heatmap' if is_unet else 'Anomaly heatmap'
        mask_label = 'Predicted segmentation mask' if is_unet else 'Defect localization'
        cells = [('Original image', x.original_path, False), (analysis_label, x.overlay_path, False), (heat_label, x.heatmap_path, False), (mask_label, x.mask_path, True)]
        row_tops = [page_h - 190, page_h - 405]
        for i, (label, path, is_mask) in enumerate(cells):
            row, col = divmod(i, 2)
            _draw_image_cell(c, path, margin + col * (cell_w + gap), row_tops[row], cell_w, cell_h, label, image_reader=ImageReader, is_mask=is_mask)

    c.setFont('Helvetica-Oblique', 8); c.setFillColorRGB(.55, .6, .63)
    c.drawString(50, 55, 'Prototype output. Scores are not calibrated probabilities or safety certification.')
    c.drawString(50, 43, 'A human quality engineer should review uncertain and high-severity cases.')
    c.save()
    pdf = b.getvalue()
    _cache_put(cache_key, pdf)
    return StreamingResponse(BytesIO(pdf), media_type='application/pdf', headers=headers)
