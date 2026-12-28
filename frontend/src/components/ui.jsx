import { useEffect, useId, useRef, useState } from 'react'
import { AlertTriangle, CheckCircle2, XCircle } from 'lucide-react'
import { api } from '../api'

// ---------- status chips ----------
const VALIDATION = {
  valid: { cls: 'bg-pass/10 text-pass ring-pass/25', Icon: CheckCircle2 },
  warning: { cls: 'bg-warn/10 text-warn ring-warn/25', Icon: AlertTriangle },
  rejected: { cls: 'bg-fail/10 text-fail ring-fail/25', Icon: XCircle },
}

export function ValidationBadge({ status }) {
  const v = VALIDATION[status] || VALIDATION.valid
  return <span className={`chip ${v.cls}`}><v.Icon size={11} />{status}</span>
}

export function LabelBadge({ label }) {
  if (!label) return null
  return label === 'good'
    ? <span className="chip bg-sky-400/10 text-sky-300 ring-sky-400/20">good</span>
    : <span className="chip bg-fuchsia-400/10 text-fuchsia-300 ring-fuchsia-400/25">{label.replaceAll('_', ' ')}</span>
}

export function SourceBadge({ source }) {
  const map = {
    upload: 'bg-indigo-400/10 text-indigo-300 ring-indigo-400/20',
    camera: 'bg-emerald-400/10 text-emerald-300 ring-emerald-400/20',
    dataset: 'bg-amber-400/10 text-amber-300 ring-amber-400/20',
  }
  return <span className={`chip capitalize ${map[source]}`}>{source}</span>
}

// ---------- numbers ----------
export function useCountUp(target, ms = 900) {
  const [v, setV] = useState(0)
  useEffect(() => {
    if (typeof target !== 'number') return
    let raf
    const start = performance.now()
    const tick = (t) => {
      const p = Math.min(1, (t - start) / ms)
      setV(Math.round(target * (1 - Math.pow(1 - p, 3))))
      if (p < 1) raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [target, ms])
  return v
}

export function StatCard({ label, value, hint, icon: Icon, tone = 'signal', spark, delay = 0 }) {
  const n = useCountUp(value)
  const tones = { signal: 'text-signal bg-signal/10', pass: 'text-pass bg-pass/10', warn: 'text-warn bg-warn/10', fail: 'text-fail bg-fail/10' }
  return (
    <div className="panel-pad spotlight animate-fadeUp group transition-all duration-300 hover:-translate-y-0.5 hover:shadow-lift hover:border-ink-600" style={{ animationDelay: `${delay}ms` }}>
      <div className="flex items-start justify-between">
        <div className="text-xs font-medium uppercase tracking-wider text-slate-500">{label}</div>
        {Icon && <div className={`rounded-lg p-1.5 transition-transform duration-300 group-hover:scale-110 group-hover:rotate-6 ${tones[tone]}`}><Icon size={15} /></div>}
      </div>
      <div className="mt-3 flex items-end justify-between gap-3">
        <div className="text-3xl font-semibold text-slate-50 tabular-nums">{n.toLocaleString()}</div>
        {spark && <Sparkline data={spark} />}
      </div>
      {hint && <div className="mt-1.5 text-xs text-slate-500">{hint}</div>}
    </div>
  )
}

export function Sparkline({ data, w = 88, h = 28 }) {
  const gid = useId().replace(/:/g, '')
  const max = Math.max(1, ...data)
  const pts = data.map((d, i) => `${(i / (data.length - 1 || 1)) * w},${h - (d / max) * (h - 2) - 1}`).join(' ')
  return (
    <svg width={w} height={h} className="overflow-visible">
      <defs>
        <linearGradient id={gid} x1="0" x2="0" y1="0" y2="1">
          <stop offset="0%" style={{ stopColor: 'rgb(var(--signal))', stopOpacity: 0.35 }} /><stop offset="100%" style={{ stopColor: 'rgb(var(--signal))', stopOpacity: 0 }} />
        </linearGradient>
      </defs>
      <polygon points={`0,${h} ${pts} ${w},${h}`} fill={`url(#${gid})`} />
      <polyline points={pts} fill="none" style={{ stroke: 'rgb(var(--signal))' }} strokeWidth="1.5" strokeLinejoin="round" />
    </svg>
  )
}

// ---------- layout helpers ----------
export function PageHeader({ eyebrow, title, desc, actions }) {
  return (
    <div className="flex flex-wrap items-end justify-between gap-4 mb-7 animate-fadeUp">
      <div>
        {eyebrow && <div className="text-[11px] font-mono uppercase tracking-[.2em] text-signal mb-1.5">{eyebrow}</div>}
        <h1 className="text-2xl font-semibold">{title}</h1>
        {desc && <p className="mt-1 text-sm text-slate-400 max-w-2xl">{desc}</p>}
      </div>
      {actions && <div className="flex gap-2">{actions}</div>}
    </div>
  )
}

export function EmptyState({ icon: Icon, title, desc, action }) {
  return (
    <div className="flex flex-col items-center justify-center text-center py-14 px-6">
      {Icon && <div className="mb-4 rounded-2xl bg-ink-800 p-3 text-slate-400 ring-1 ring-ink-600"><Icon size={22} /></div>}
      <div className="font-medium text-slate-200">{title}</div>
      {desc && <p className="mt-1 text-sm text-slate-500 max-w-sm">{desc}</p>}
      {action && <div className="mt-5">{action}</div>}
    </div>
  )
}

export function ErrorNote({ error }) {
  if (!error) return null
  return (
    <div className="flex items-start gap-2 rounded-xl border border-fail/30 bg-fail/10 px-3.5 py-2.5 text-sm text-rose-200">
      <XCircle size={16} className="mt-0.5 shrink-0 text-fail" />{error}
    </div>
  )
}

export const Skeleton = ({ className = '' }) => <div className={`skeleton ${className}`} />

// ---------- protected images ----------
const blobCache = new Map() // path -> object URL, kept for the session so grids don't refetch

/** <img> for protected endpoints (fetches with the bearer token, lazy-loads when visible). */
export function AuthImage({ path, className = '', alt = '', style }) {
  const [src, setSrc] = useState(blobCache.get(path) || null)
  const [failed, setFailed] = useState(false)
  const ref = useRef(null)

  useEffect(() => {
    if (blobCache.has(path)) { setSrc(blobCache.get(path)); return }
    let alive = true
    const load = () => api.blob(path)
      .then((b) => { const u = URL.createObjectURL(b); blobCache.set(path, u); if (alive) setSrc(u) })
      .catch(() => alive && setFailed(true))
    const el = ref.current
    if (!el || !('IntersectionObserver' in window)) { load(); return () => { alive = false } }
    const io = new IntersectionObserver(([e]) => { if (e.isIntersecting) { io.disconnect(); load() } }, { rootMargin: '200px' })
    io.observe(el)
    return () => { alive = false; io.disconnect() }
  }, [path])

  if (failed) return <div ref={ref} className={`${className} bg-ink-800 grid place-items-center text-xs text-slate-500`}>unavailable</div>
  if (!src) return <div ref={ref} className={`${className} skeleton`} />
  return <img src={src} alt={alt} style={style} className={`${className} animate-[fadeUp_.3s_ease-out]`} draggable={false} />
}

// ---------- detection results ----------
export function VerdictBadge({ prediction, size = 'sm' }) {
  if (!prediction) return <span className="chip bg-ink-700/60 text-slate-400 ring-ink-600">not inspected</span>
  const bad = prediction.is_defective
  const cls = bad ? 'bg-fail/15 text-fail ring-fail/30' : 'bg-pass/10 text-pass ring-pass/25'
  return (
    <span className={`chip ${cls} ${size === 'lg' ? 'text-xs px-3 py-1' : ''}`}>
      <span className={`h-1.5 w-1.5 rounded-full ${bad ? 'bg-fail' : 'bg-pass'}`} />
      {bad ? 'DEFECT' : 'PASS'} · {Math.round(prediction.normalized_score)}
    </span>
  )
}

/** Semi-circular gauge, 0–100 with the decision threshold at 50. */
export function ScoreGauge({ value, size = 160 }) {
  const v = Math.max(0, Math.min(100, value))
  const r = size / 2 - 12
  const cx = size / 2
  const cy = size / 2
  const arc = (from, to) => {
    const a0 = Math.PI * (1 - from / 100)
    const a1 = Math.PI * (1 - to / 100)
    return `M ${cx + r * Math.cos(a0)} ${cy - r * Math.sin(a0)} A ${r} ${r} 0 0 1 ${cx + r * Math.cos(a1)} ${cy - r * Math.sin(a1)}`
  }
  const bad = v >= 50
  const color = bad ? '#F43F5E' : v >= 35 ? '#FBBF24' : '#34D399'
  const needle = Math.PI * (1 - v / 100)
  return (
    <svg width={size} height={size / 2 + 22} viewBox={`0 0 ${size} ${size / 2 + 22}`} role="img" aria-label={`Anomaly score ${Math.round(v)} of 100`}>
      <path d={arc(0, 100)} style={{ stroke: 'rgb(var(--ink-700))' }} strokeWidth="10" fill="none" strokeLinecap="round" />
      <path d={arc(0, v || 0.01)} stroke={color} strokeWidth="10" fill="none" strokeLinecap="round" />
      <line x1={cx} y1={cy - r - 9} x2={cx} y2={cy - r + 9} style={{ stroke: 'rgb(var(--slate-400))' }} strokeWidth="1.5" strokeDasharray="2 2" />
      <line x1={cx} y1={cy} x2={cx + (r - 18) * Math.cos(needle)} y2={cy - (r - 18) * Math.sin(needle)} style={{ stroke: 'rgb(var(--slate-200))' }} strokeWidth="2" strokeLinecap="round" />
      <circle cx={cx} cy={cy} r="4" style={{ fill: 'rgb(var(--slate-200))' }} />
      <text x={cx} y={cy + 20} textAnchor="middle" style={{ fill: 'rgb(var(--slate-50))' }} fontSize="18" fontWeight="600">{Math.round(v)}</text>
    </svg>
  )
}

// ---------- Milestone 3: severity & decisions ----------
export const SEVERITY = {
  critical: { label: 'Critical', cls: 'bg-fail/15 text-fail ring-fail/30', color: '#F43F5E' },
  high: { label: 'High', cls: 'bg-orange-400/15 text-orange-300 ring-orange-400/30', color: '#FB923C' },
  medium: { label: 'Medium', cls: 'bg-warn/15 text-warn ring-warn/30', color: '#FBBF24' },
  low: { label: 'Low', cls: 'bg-pass/10 text-pass ring-pass/25', color: '#34D399' },
  none: { label: 'No defect', cls: 'bg-ink-700/60 text-slate-400 ring-ink-600', color: '#475569' },
}
export const DECISION = {
  pass: { label: 'PASS', cls: 'bg-pass/15 text-pass ring-pass/30' },
  accept: { label: 'ACCEPT', cls: 'bg-emerald-400/10 text-emerald-300 ring-emerald-400/25' },
  review: { label: 'REVIEW', cls: 'bg-sky-400/15 text-sky-300 ring-sky-400/30' },
  rework: { label: 'REWORK', cls: 'bg-orange-400/15 text-orange-300 ring-orange-400/30' },
  reject: { label: 'REJECT', cls: 'bg-fail/15 text-fail ring-fail/30' },
}
export function SeverityBadge({ level, score }) {
  const s = SEVERITY[level] || SEVERITY.none
  return <span className={`chip ${s.cls}`}>{s.label}{score != null && level !== 'none' ? ` · ${Math.round(score)}` : ''}</span>
}
export function DecisionBadge({ assessment, size = 'sm' }) {
  if (!assessment) return null
  const d = assessment.final_decision || assessment.decision
  const m = DECISION[d] || DECISION.review
  return <span className={`chip font-mono font-semibold tracking-wide ${m.cls} ${size === 'lg' ? 'px-3 py-1 text-xs' : ''}`}>{m.label}{assessment.review_status === 'resolved' ? ' ✓' : ''}</span>
}
export const DISPOSITION = {
  released: 'border-pass/40 bg-pass/10 text-emerald-100',
  conditional: 'border-orange-400/40 bg-orange-400/10 text-orange-100',
  rejected: 'border-fail/40 bg-fail/10 text-rose-100',
  on_hold: 'border-sky-400/40 bg-sky-400/10 text-sky-100',
  not_inspected: 'border-ink-600 bg-ink-850 text-slate-400',
}
export const fmtType = (t) => (t ? t.replaceAll('_', ' ') : 'unclassified')

export const pct = (x, d = 1) => (x == null ? '—' : `${(x * 100).toFixed(d)}%`)

// ---------- formatting ----------
// API timestamps are UTC. SQLite may serialize them without an offset, so
// explicitly mark those values as UTC before displaying local time.
export const parseTimestamp = (s) => {
  if (!s) return null
  if (/^\d{4}-\d{2}-\d{2}$/.test(s)) return new Date(`${s}T00:00:00`)
  return new Date(/(?:Z|[+-]\d{2}:?\d{2})$/.test(s) ? s : `${s}Z`)
}
export const fmtDate = (s) => {
  const d = parseTimestamp(s)
  if (!d || Number.isNaN(d.getTime())) return '—'
  return d.toLocaleString(undefined, { year: 'numeric', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit', timeZoneName: 'short' })
}
export const fmtBytes = (n) => (n > 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.round(n / 1024)} KB`)
export function timeAgo(s) {
  const d = (Date.now() - parseTimestamp(s).getTime()) / 1000
  if (d < 60) return 'just now'
  if (d < 3600) return `${Math.floor(d / 60)}m ago`
  if (d < 86400) return `${Math.floor(d / 3600)}h ago`
  return `${Math.floor(d / 86400)}d ago`
}
export const initials = (name = '') => name.split(/\s+/).map((p) => p[0]).slice(0, 2).join('').toUpperCase()
