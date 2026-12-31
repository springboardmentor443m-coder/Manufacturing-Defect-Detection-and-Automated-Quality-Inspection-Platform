import { Activity, Boxes, ScanLine } from 'lucide-react';

export const CATEGORY_ORDER = ['bottle', 'metal_nut', 'hazelnut', 'carpet', 'toothbrush', 'leather', 'wood'];

export const CHART_COLORS = {
  cobalt: '#2f4bff',
  cobaltSoft: '#eef1ff',
  orange: '#ff6b2c',
  orangeSoft: '#fff1e8',
  good: '#0d9468',
  goodSoft: '#e5f6ef',
  amber: '#b56b0c',
  amberSoft: '#fff3dc',
  danger: '#d24141',
  dangerSoft: '#fdeceb',
  slate: '#8b95ab',
  ink: '#121624',
  ink2: '#343b4d',
  muted: '#687084',
  grid: '#e9ecf2',
  axis: '#7b8193',
  track: '#eef0f5',
};

export const CATEGORY_COLORS = {
  bottle: '#2f4bff',
  metal_nut: '#ff6b2c',
  hazelnut: '#0d9468',
  carpet: '#b56b0c',
  toothbrush: '#7c5cff',
  leather: '#d24141',
  wood: '#2f8f9d',
};

export const FALLBACK_COLORS = ['#2f4bff', '#ff6b2c', '#0d9468', '#b56b0c', '#7c5cff', '#d24141', '#2f8f9d', '#8b95ab'];

export const MODEL_THEMES = {
  patchcore: {
    icon: Activity,
    accent: '#2f4bff',
    soft: '#eef1ff',
    iconText: 'text-cobalt',
    iconBg: 'bg-cobalt-soft',
  },
  unet: {
    icon: ScanLine,
    accent: '#ff6b2c',
    soft: '#fff1e8',
    iconText: 'text-[#d9531e]',
    iconBg: 'bg-orange-soft',
  },
  classifier: {
    icon: Boxes,
    accent: '#0d9468',
    soft: '#e5f6ef',
    iconText: 'text-good',
    iconBg: 'bg-good-soft',
  },
};

export const DECISION_STYLES = {
  pass: 'border-good/20 bg-good-soft text-good',
  review: 'border-amber/20 bg-amber-soft text-amber',
  manual_review: 'border-amber/20 bg-amber-soft text-amber',
  rework: 'border-orange/25 bg-orange-soft text-[#c2410c]',
  reject: 'border-danger/20 bg-danger-soft text-danger',
};

export function pretty(value) {
  return String(value ?? '')
    .replaceAll('_', ' ')
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

export function categoryColor(category, index = 0) {
  return CATEGORY_COLORS[category] || FALLBACK_COLORS[index % FALLBACK_COLORS.length];
}

export function formatNumber(value) {
  const n = Number(value);
  return Number.isFinite(n) ? new Intl.NumberFormat('en-US').format(n) : '0';
}

export function formatPercent(value, digits = 1) {
  const n = Number(value);
  return `${(Number.isFinite(n) ? n : 0).toFixed(digits)}%`;
}

export function formatLatency(ms) {
  const n = Number(ms);
  if (!Number.isFinite(n)) return '—';
  if (n >= 1000) return `${(n / 1000).toFixed(2)} s`;
  return `${Math.round(n)} ms`;
}

export function formatModelScore(model, value) {
  const n = Number(value);
  if (!Number.isFinite(n)) return '—';
  if (model === 'classifier') return `${(n * 100).toFixed(1)}%`;
  if (model === 'unet') return n.toFixed(3);
  return n.toFixed(2);
}

export function toLocalISO(date) {
  const y = date.getFullYear();
  const m = String(date.getMonth() + 1).padStart(2, '0');
  const d = String(date.getDate()).padStart(2, '0');
  return `${y}-${m}-${d}`;
}

export function parseLocalDate(iso) {
  if (!iso) return null;
  const d = new Date(`${iso}T00:00:00`);
  return Number.isNaN(d.getTime()) ? null : d;
}

export function formatDate(iso, options = { month: 'short', day: 'numeric', year: 'numeric' }) {
  const d = parseLocalDate(iso);
  return d ? d.toLocaleDateString(undefined, options) : '—';
}

export function formatDateTime(iso, options) {
  if (!iso) return '—';
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return '—';
  return d.toLocaleString(undefined, options || { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
}

export function localDateRange(days, from = new Date()) {
  const end = new Date(from.getFullYear(), from.getMonth(), from.getDate());
  const start = new Date(end.getFullYear(), end.getMonth(), end.getDate() - (days - 1));
  return { startDate: toLocalISO(start), endDate: toLocalISO(end) };
}

export function defectNameFromLabel(raw) {
  const text = String(raw ?? '').trim();
  if (!text) return null;
  for (const category of [...CATEGORY_ORDER].sort((a, b) => b.length - a.length)) {
    if (text.startsWith(`${category}_`)) return text.slice(category.length + 1);
  }
  return text;
}

export function findingLabel(row) {
  if (!row) return '—';
  if (row.inspection_result === 'Normal') return 'No defect';
  if (!row.defect_type) return 'Unclassified';
  const name = defectNameFromLabel(row.defect_type);
  return name ? pretty(name) : 'Unclassified';
}

export function qualityTone(score) {
  const n = Number(score);
  if (n >= 85) return { text: 'text-good', bg: 'bg-good-soft', hex: '#0d9468' };
  if (n >= 70) return { text: 'text-cobalt', bg: 'bg-cobalt-soft', hex: '#2f4bff' };
  if (n >= 60) return { text: 'text-amber', bg: 'bg-amber-soft', hex: '#b56b0c' };
  return { text: 'text-danger', bg: 'bg-danger-soft', hex: '#d24141' };
}
