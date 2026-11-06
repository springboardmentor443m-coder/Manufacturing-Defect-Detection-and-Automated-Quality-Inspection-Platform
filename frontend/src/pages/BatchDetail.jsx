import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import { api } from '../api'
import { can, useAuth } from '../auth.jsx'
import { AuthImage, ErrorNote, LabelBadge, ValidationBadge, fmtBytes, fmtDate } from '../components/ui.jsx'

export default function BatchDetail() {
  const { id } = useParams()
  const { user } = useAuth()
  const navigate = useNavigate()
  const [batch, setBatch] = useState(null)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState(null)
  const [filter, setFilter] = useState('all')

  useEffect(() => { api.batch(id).then(setBatch).catch((e) => setError(e.message)) }, [id])

  const remove = async () => {
    if (!window.confirm(`Delete batch "${batch.name}" and its ${batch.image_count} images?`)) return
    try { await api.deleteBatch(id); navigate('/batches') } catch (e) { setError(e.message) }
  }

  if (error) return <ErrorNote error={error} />
  if (!batch) return <div className="text-slate-500">Loading…</div>

  const images = batch.images.filter((i) => filter === 'all' || i.validation_status === filter)

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap justify-between gap-3">
        <div>
          <h1 className="text-2xl font-semibold">{batch.name}</h1>
          <p className="text-sm text-slate-500">
            {batch.product_category} · {batch.source} · {batch.image_count} images · {fmtDate(batch.created_at)} by {batch.created_by_name}
          </p>
        </div>
        {can.inspect(user) && <button className="btn-ghost text-rose-600" onClick={remove}>Delete batch</button>}
      </div>

      <div className="flex gap-2 text-sm">
        {['all', 'valid', 'warning', 'rejected'].map((f) => (
          <button key={f} onClick={() => setFilter(f)}
            className={`rounded-full px-3 py-1 border ${filter === f ? 'bg-slate-900 text-white border-slate-900' : 'border-slate-300'}`}>
            {f} {f === 'all' ? `(${batch.image_count})` : `(${batch[`${f}_count`]})`}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-3">
        {images.map((img) => (
          <button key={img.id} onClick={() => setSelected(img)} className="card p-2 text-left hover:ring-2 hover:ring-indigo-400">
            <AuthImage imageId={img.id} className="w-full aspect-square object-cover rounded-lg" alt={img.original_filename} />
            <div className="mt-2 text-xs truncate">{img.original_filename}</div>
            <div className="mt-1 flex flex-wrap gap-1"><ValidationBadge status={img.validation_status} /><LabelBadge label={img.ground_truth_label} /></div>
          </button>
        ))}
      </div>

      {selected && <ImageModal img={selected} onClose={() => setSelected(null)} />}
    </div>
  )
}

function ImageModal({ img, onClose }) {
  const hasMask = img.ground_truth_label && img.ground_truth_label !== 'good'
  return (
    <div className="fixed inset-0 bg-black/60 flex items-center justify-center p-4 z-50" onClick={onClose}>
      <div className="bg-white rounded-xl max-w-4xl w-full max-h-[90vh] overflow-auto p-5" onClick={(e) => e.stopPropagation()}>
        <div className="flex justify-between mb-4">
          <h2 className="font-semibold">{img.original_filename}</h2>
          <button onClick={onClose} className="text-slate-500 hover:text-slate-900">Close ✕</button>
        </div>
        <div className={`grid gap-4 ${hasMask ? 'md:grid-cols-2' : ''}`}>
          <AuthImage imageId={img.id} className="w-full rounded-lg" />
          {hasMask && (
            <div>
              <AuthImage imageId={img.id} kind="mask" className="w-full rounded-lg bg-black" />
              <p className="text-xs text-slate-500 mt-1">Ground-truth defect mask (MVTec AD)</p>
            </div>
          )}
        </div>
        <dl className="grid grid-cols-2 sm:grid-cols-4 gap-3 mt-4 text-sm">
          <Info k="Validation" v={<ValidationBadge status={img.validation_status} />} />
          <Info k="Inspection" v={img.inspection_status} />
          <Info k="Resolution" v={`${img.width}×${img.height} · ${img.channels}ch`} />
          <Info k="File size" v={fmtBytes(img.file_size)} />
          <Info k="Sharpness" v={img.blur_score} />
          <Info k="Brightness" v={img.brightness} />
          <Info k="Contrast" v={img.contrast} />
          <Info k="Ground truth" v={img.ground_truth_label || '—'} />
        </dl>
        {img.validation_messages.length > 0 && (
          <ul className="mt-4 text-sm list-disc pl-5 text-amber-700">{img.validation_messages.map((m) => <li key={m}>{m}</li>)}</ul>
        )}
      </div>
    </div>
  )
}

const Info = ({ k, v }) => (
  <div><dt className="text-slate-500 text-xs">{k}</dt><dd className="font-medium">{v}</dd></div>
)
