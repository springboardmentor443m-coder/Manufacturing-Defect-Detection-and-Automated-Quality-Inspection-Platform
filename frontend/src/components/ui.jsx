import { useEffect, useState } from 'react'
import { api } from '../api'

const VALIDATION_STYLES = {
  valid: 'bg-emerald-100 text-emerald-700',
  warning: 'bg-amber-100 text-amber-700',
  rejected: 'bg-rose-100 text-rose-700',
}

export function ValidationBadge({ status }) {
  return <span className={`badge ${VALIDATION_STYLES[status] || 'bg-slate-100'}`}>{status}</span>
}

export function LabelBadge({ label }) {
  if (!label) return null
  const good = label === 'good'
  return (
    <span className={`badge ${good ? 'bg-sky-100 text-sky-700' : 'bg-fuchsia-100 text-fuchsia-700'}`}>
      {good ? 'good' : `defect: ${label}`}
    </span>
  )
}

export function StatCard({ label, value, hint }) {
  return (
    <div className="card">
      <div className="text-sm text-slate-500">{label}</div>
      <div className="mt-1 text-3xl font-semibold">{value}</div>
      {hint && <div className="mt-1 text-xs text-slate-400">{hint}</div>}
    </div>
  )
}

export function ErrorNote({ error }) {
  if (!error) return null
  return <div className="rounded-lg bg-rose-50 border border-rose-200 text-rose-700 text-sm px-3 py-2">{error}</div>
}

/** <img> for protected image endpoints (fetches with the bearer token). */
export function AuthImage({ imageId, kind = 'file', className, alt = '' }) {
  const [src, setSrc] = useState(null)
  useEffect(() => {
    let url
    let alive = true
    api.imageBlob(imageId, kind)
      .then((b) => { url = URL.createObjectURL(b); if (alive) setSrc(url) })
      .catch(() => alive && setSrc(null))
    return () => { alive = false; if (url) URL.revokeObjectURL(url) }
  }, [imageId, kind])
  if (!src) return <div className={`${className} bg-slate-100 animate-pulse`} />
  return <img src={src} alt={alt} className={className} />
}

export const fmtDate = (s) => new Date(s).toLocaleString()
export const fmtBytes = (n) => (n > 1048576 ? `${(n / 1048576).toFixed(1)} MB` : `${Math.round(n / 1024)} KB`)
