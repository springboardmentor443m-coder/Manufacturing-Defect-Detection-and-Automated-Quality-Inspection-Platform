from collections import Counter, defaultdict
from datetime import date, datetime, time as dt_time, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.security import current_user
from app.db.database import get_db
from app.models.entities import Inspection, User
from app.services.model_registry import CATEGORIES

router = APIRouter(prefix='/analytics', tags=['Analytics'])

MODEL_INFO = {
    'patchcore': {
        'label': 'PatchCore',
        'description': 'Normal-only anomaly detection',
        'score_label': 'Avg anomaly score',
    },
    'unet': {
        'label': 'U-Net',
        'description': 'Pixel-level defect segmentation',
        'score_label': 'Avg max probability',
    },
    'classifier': {
        'label': 'ResNet18 Classifier',
        'description': 'Semantic defect classification',
        'score_label': 'Avg confidence',
    },
}
RECENT_MODEL_LABELS = {
    'patchcore': 'PatchCore',
    'unet': 'U-Net',
    'classifier': 'Defect Classification',
}
DECISION_WEIGHTS = {
    'pass': 1.0,
    'review': 0.5,
    'manual_review': 0.5,
    'rework': 0.25,
    'reject': 0.0,
}
QUALITY_SCORE_FORMULA = (
    'Outcome-weighted average across recorded inspections: '
    'pass = 100, manual_review/review = 50, rework = 25, reject = 0.'
)


@router.get('/overview')
def overview(db: Session = Depends(get_db), u: User = Depends(current_user)):
    rows = db.query(Inspection).filter(Inspection.user_id == u.id).all()
    total = len(rows)
    defects = sum(x.decision != 'pass' for x in rows)
    return {
        'total_inspections': total,
        'defect_or_review_count': defects,
        'pass_count': sum(x.decision == 'pass' for x in rows),
        'review_count': sum(x.decision in ('review', 'manual_review') for x in rows),
        'rework_count': sum(x.decision == 'rework' for x in rows),
        'reject_count': sum(x.decision == 'reject' for x in rows),
        'defect_rate_percent': round(defects * 100 / total, 2) if total else 0,
        'by_category': [{'category': c, 'count': sum(x.category == c for x in rows)} for c in sorted(set(x.category for x in rows))],
        'recent': [],
    }


@router.get('/trends')
def trends(db: Session = Depends(get_db), u: User = Depends(current_user)):
    rows = db.query(Inspection).filter(Inspection.user_id == u.id).order_by(Inspection.created_at).all()
    out = {}
    for x in rows:
        d = x.created_at.date().isoformat()
        out.setdefault(d, {'date': d, 'inspections': 0, 'defects': 0})
        out[d]['inspections'] += 1
        out[d]['defects'] += int(x.decision != 'pass')
    return list(out.values())


def _decision(row):
    return str(row.decision or '').strip().lower()


def _is_pass(row):
    return _decision(row) == 'pass'


def _quality_weight(row):
    return DECISION_WEIGHTS.get(_decision(row), 0.0)


def _percent(part, total):
    return round(part * 100.0 / total, 2) if total else 0.0


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _summarize(rows):
    total = len(rows)
    normal = sum(1 for x in rows if _is_pass(x))
    defective = total - normal
    quality_sum = sum(_quality_weight(x) for x in rows)
    latencies = [float(x.latency_ms) for x in rows if getattr(x, 'latency_ms', None) is not None]
    areas = [
        float(x.defect_area_percent)
        for x in rows
        if getattr(x, 'model_name', None) != 'classifier' and getattr(x, 'defect_area_percent', None) is not None
    ]
    return {
        'total_inspections': total,
        'normal_products': normal,
        'defective_products': defective,
        'pass_rate_percent': _percent(normal, total),
        'defect_rate_percent': _percent(defective, total),
        'quality_score': round(quality_sum * 100.0 / total, 2) if total else 0.0,
        'review_count': sum(1 for x in rows if _decision(x) in ('review', 'manual_review')),
        'rework_count': sum(1 for x in rows if _decision(x) == 'rework'),
        'reject_count': sum(1 for x in rows if _decision(x) == 'reject'),
        'avg_latency_ms': round(_mean(latencies), 1),
        'avg_defect_area_percent': round(_mean(areas), 2),
    }


def _parse_category_filter(raw):
    if not raw:
        return []
    values = []
    for item in str(raw).split(','):
        token = item.strip().lower()
        if token and token != 'all':
            values.append(token)
    valid = set(CATEGORIES) | {'unknown'}
    invalid = sorted({c for c in values if c not in valid})
    if invalid:
        raise HTTPException(400, f"Unsupported category filter: {', '.join(invalid)}")
    return sorted(set(values))


def _filter_rows(rows, start_date, end_date, categories):
    allowed = set(categories or [])
    out = []
    for x in rows:
        category = str(x.category or '')
        if allowed and category not in allowed:
            continue
        if start_date or end_date:
            if not x.created_at:
                continue
            day = x.created_at.date()
            if start_date and day < start_date:
                continue
            if end_date and day > end_date:
                continue
        out.append(x)
    return out


def _bucket_meta(day, granularity):
    if isinstance(day, datetime):
        day = day.date()
    if granularity == 'weekly':
        start = day - timedelta(days=day.weekday())
        end = start + timedelta(days=6)
        return start, end, start.isoformat(), f"Week of {start.strftime('%b %d')}"
    if granularity == 'monthly':
        start = day.replace(day=1)
        next_month = (start.replace(day=28) + timedelta(days=4)).replace(day=1)
        end = next_month - timedelta(days=1)
        return start, end, f'{day.year:04d}-{day.month:02d}', day.strftime('%b %Y')
    return day, day, day.isoformat(), day.strftime('%b %d')


def _bucket_sequence(min_day, max_day, granularity):
    out = []
    if granularity == 'weekly':
        cur = min_day - timedelta(days=min_day.weekday())
        last = max_day - timedelta(days=max_day.weekday())
        while cur <= last:
            out.append(_bucket_meta(cur, 'weekly'))
            cur += timedelta(days=7)
    elif granularity == 'monthly':
        cur = min_day.replace(day=1)
        last = max_day.replace(day=1)
        while cur <= last:
            out.append(_bucket_meta(cur, 'monthly'))
            cur = (cur.replace(day=28) + timedelta(days=4)).replace(day=1)
    else:
        cur = min_day
        while cur <= max_day:
            out.append(_bucket_meta(cur, 'daily'))
            cur += timedelta(days=1)
    return out


def _build_series(rows, granularity):
    dated = [x for x in rows if x.created_at]
    if not dated:
        return []
    grouped = defaultdict(list)
    min_day = max_day = None
    for x in dated:
        day = x.created_at.date()
        min_day = day if min_day is None or day < min_day else min_day
        max_day = day if max_day is None or day > max_day else max_day
        _, _, key, _ = _bucket_meta(day, granularity)
        grouped[key].append(x)
    series = []
    for start, end, key, label in _bucket_sequence(min_day, max_day, granularity):
        summary = _summarize(grouped.get(key, []))
        series.append({
            'period': key,
            'label': label,
            'start_date': start.isoformat(),
            'end_date': end.isoformat(),
            'inspections': summary['total_inspections'],
            'normal_products': summary['normal_products'],
            'defective_products': summary['defective_products'],
            'defect_rate_percent': summary['defect_rate_percent'],
            'quality_score': summary['quality_score'],
        })
    return series


def _category_performance(rows):
    grouped = defaultdict(list)
    for x in rows:
        grouped[str(x.category or 'unknown')].append(x)
    present = set(grouped)
    ordered = [c for c in CATEGORIES if c in present] + sorted(c for c in present if c not in CATEGORIES)
    total = len(rows)
    out = []
    for category in ordered:
        group = grouped[category]
        summary = _summarize(group)
        out.append({
            'category': category,
            **summary,
            'share_percent': _percent(len(group), total),
        })
    return out


def _parse_defect_label(label):
    text = str(label)
    for category in sorted(CATEGORIES, key=len, reverse=True):
        prefix = category + '_'
        if text.startswith(prefix):
            return category, text[len(prefix):]
    return None, text


def _defect_types(rows):
    grouped = {}
    total_defects = 0
    for x in rows:
        if _is_pass(x):
            continue
        total_defects += 1
        raw = str(x.defect_type or '').strip()
        if raw:
            category, defect_name = _parse_defect_label(raw)
            key = (raw, category or str(x.category or 'unknown'))
            if key not in grouped:
                grouped[key] = {
                    'defect_type': raw,
                    'defect_name': defect_name,
                    'category': key[1],
                    'count': 0,
                }
        else:
            key = ('unclassified', str(x.category or 'unknown'))
            if key not in grouped:
                grouped[key] = {
                    'defect_type': 'unclassified',
                    'defect_name': None,
                    'category': key[1],
                    'count': 0,
                }
        grouped[key]['count'] += 1
    out = sorted(grouped.values(), key=lambda d: (-d['count'], d['defect_type'], d['category']))
    for item in out:
        item['share_percent'] = _percent(item['count'], total_defects)
    return out


def _defect_distribution(rows):
    counts = Counter()
    total_defects = 0
    for x in rows:
        if _is_pass(x):
            continue
        total_defects += 1
        counts[str(x.category or 'unknown')] += 1
    present = set(counts)
    ordered = [c for c in CATEGORIES if c in present] + sorted(c for c in present if c not in CATEGORIES)
    by_category = [
        {'category': category, 'count': counts[category], 'share_percent': _percent(counts[category], total_defects)}
        for category in ordered
    ]
    return {
        'by_category': by_category,
        'by_defect_type': _defect_types(rows),
        'total_defective_products': total_defects,
    }


def _model_stats(rows):
    out = []
    for model in ('patchcore', 'unet', 'classifier'):
        subset = [x for x in rows if str(x.model_name or '') == model]
        summary = _summarize(subset)
        scores = [float(x.anomaly_score) for x in subset if getattr(x, 'anomaly_score', None) is not None]
        info = MODEL_INFO[model]
        out.append({
            'model': model,
            'label': info['label'],
            'description': info['description'],
            'score_label': info['score_label'],
            'total_inspections': summary['total_inspections'],
            'normal_products': summary['normal_products'],
            'defective_products': summary['defective_products'],
            'pass_rate_percent': summary['pass_rate_percent'],
            'defect_rate_percent': summary['defect_rate_percent'],
            'quality_score': summary['quality_score'],
            'avg_latency_ms': summary['avg_latency_ms'],
            'avg_score': round(_mean(scores), 4),
            'avg_defect_area_percent': None if model == 'classifier' else summary['avg_defect_area_percent'],
        })
    return out


def _recent_rows(rows, limit=10):
    ordered = sorted(rows, key=lambda x: (x.created_at or datetime.min, x.id or 0), reverse=True)
    recent = []
    for x in ordered[:limit]:
        normal = _is_pass(x)
        recent.append({
            'id': x.id,
            'filename': x.filename,
            'category': x.category,
            'model': RECENT_MODEL_LABELS.get(x.model_name, x.model_name),
            'model_id': x.model_name,
            'model_name': x.model_name,
            'inspection_result': 'Normal' if normal else 'Defective',
            'decision': _decision(x),
            'qc_decision': x.decision,
            'defect_type': x.defect_type,
            'anomaly_score': float(x.anomaly_score or 0),
            'defect_area_percent': float(x.defect_area_percent or 0),
            'severity': x.severity,
            'latency_ms': float(x.latency_ms or 0),
            'created_at': x.created_at.isoformat() if x.created_at else None,
        })
    return recent


def _build_dashboard(rows, all_rows, start_date=None, end_date=None, categories=None):
    all_dated = [x.created_at.date() for x in all_rows if x.created_at]
    all_category_counts = Counter(str(x.category or 'unknown') for x in all_rows)
    present = set(all_category_counts)
    ordered_present = [c for c in CATEGORIES if c in present] + sorted(c for c in present if c not in CATEGORIES)
    quality = _summarize(rows)
    return {
        'meta': {
            'generated_at': datetime.now(timezone.utc).isoformat(),
            'filters': {
                'start_date': start_date.isoformat() if start_date else None,
                'end_date': end_date.isoformat() if end_date else None,
                'categories': list(categories or []),
            },
            'available_categories': [
                {'category': category, 'count': all_category_counts[category]} for category in ordered_present
            ],
            'available_date_range': {
                'min_date': min(all_dated).isoformat() if all_dated else None,
                'max_date': max(all_dated).isoformat() if all_dated else None,
            },
            'quality_score_formula': QUALITY_SCORE_FORMULA,
            'decision_weights': DECISION_WEIGHTS,
            'score_caveat': (
                'Raw model scores are not calibrated probabilities. PatchCore distances, U-Net pixel '
                'probabilities and classifier softmax confidence are tracked per model and should be '
                'validated against category-specific thresholds.'
            ),
        },
        'kpis': {
            **quality,
        },
        'trends': {
            'daily': _build_series(rows, 'daily'),
            'weekly': _build_series(rows, 'weekly'),
            'monthly': _build_series(rows, 'monthly'),
        },
        'category_performance': _category_performance(rows),
        'defect_distribution': _defect_distribution(rows),
        'model_stats': _model_stats(rows),
        'recent': _recent_rows(rows),
    }


@router.get('/dashboard')
def dashboard(
    start_date: date | None = None,
    end_date: date | None = None,
    category: str | None = None,
    db: Session = Depends(get_db),
    u: User = Depends(current_user),
):
    if start_date and end_date and start_date > end_date:
        raise HTTPException(400, 'start_date must be on or before end_date')
    categories = _parse_category_filter(category)
    all_rows = db.query(Inspection).filter(Inspection.user_id == u.id).all()
    rows = _filter_rows(all_rows, start_date, end_date, categories)
    return _build_dashboard(rows, all_rows, start_date, end_date, categories)
