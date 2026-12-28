import { useCallback, useEffect, useMemo, useState } from 'react'
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom'
import {
  ArrowLeft, ChevronLeft, ChevronRight, FileText, Grid2x2, Grid3x3, Layers2, Loader2, Maximize2, RotateCcw, ScanSearch, SlidersHorizontal, Trash2, X, ZoomIn, ZoomOut,
} from 'lucide-react'
import { api } from '../api'
import { can, useAuth } from '../auth.jsx'
import { useToast } from '../components/Toast.jsx'
import {
  AuthImage, DISPOSITION, DecisionBadge, EmptyState, ErrorNote, LabelBadge, PageHeader, ScoreGauge, SeverityBadge, Skeleton, SourceBadge, ValidationBadge,
  VerdictBadge, fmtBytes, fmtDate, fmtType,
} from '../components/ui.jsx'

export default function BatchDetail() {
  const { id } = useParams()
  const [search] = useSearchParams()
  const { user } = useAuth()
  const toast = useToast()
  const navigate = useNavigate()
  const [batch, setBatch] = useState(null)
  const [error, setError] = useState('')
  const [filter, setFilter] = useState('all')
  const [label, setLabel] = useState('all')
  const [verdict, setVerdict] = useState('all')
  const [dense, setDense] = useState(false)
  const [open, setOpen] = useState(null) // index into `images`
  const [confirmDelete, setConfirmDelete] = useState(false)

  const load = useCallback(() => api.batch(id).then(setBatch).catch((e) => setError(e.message)), [id])
  useEffect(() => { load() }, [load])
  // Poll while the detection model works through the batch
  useEffect(() => {
    if (!batch?.inspecting) return
    const t = setInterval(load, 1200)
    return () => clearInterval(t)
  }, [batch?.inspecting, load])

  const runInspection = async (rerun = false) => {
    try {
      await api.inspectBatch(id, rerun)
      toast('Inspection started', { desc: `PatchCore · ${batch.product_category}`, type: 'info' })
      setBatch((b) => ({ ...b, inspecting: true }))
    } catch (e) { toast('Cannot run inspection', { type: 'error', desc: e.message }) }
  }

  const images = useMemo(() => (batch?.images || []).filter((i) =>
    (filter === 'all' || i.validation_status === filter) && (label === 'all' || i.ground_truth_label === label) &&
    (verdict === 'all' || (verdict === 'defect' ? i.prediction?.is_defective : verdict === 'pass' ? i.prediction && !i.prediction.is_defective : !i.prediction))), [batch, filter, label, verdict])

  // Deep link: /app/batches/7?image=123 opens that image
  useEffect(() => {
    const want = search.get('image')
    if (want && batch && open === null) {
      const idx = images.findIndex((i) => String(i.id) === want)
      if (idx >= 0) setOpen(idx)
    }
  }, [batch]) // eslint-disable-line react-hooks/exhaustive-deps
  const labels = useMemo(() => [...new Set((batch?.images || []).map((i) => i.ground_truth_label).filter(Boolean))].sort(), [batch])

  const remove = async () => {
    try { await api.deleteBatch(id); toast('Batch deleted', { desc: batch.name }); navigate('/app/batches') }
    catch (e) { toast('Delete failed', { type: 'error', desc: e.message }) }
  }

  if (error) return <ErrorNote error={error} />
  if (!batch) return <div className="space-y-4"><Skeleton className="h-16 w-1/2" /><div className="grid grid-cols-2 md:grid-cols-5 gap-3">{[...Array(10)].map((_, i) => <Skeleton key={i} className="aspect-square rounded-2xl" />)}</div></div>

  const counts = { all: batch.image_count, valid: batch.valid_count, warning: batch.warning_count, rejected: batch.rejected_count }

  return (
    <>
      <Link to="/app/batches" className="mb-4 inline-flex items-center gap-1.5 text-sm text-slate-400 hover:text-slate-100"><ArrowLeft size={15} />All batches</Link>
      <PageHeader eyebrow={`Batch #${batch.id}`} title={batch.name}
        desc={<span className="flex flex-wrap items-center gap-2"><SourceBadge source={batch.source} /><span className="font-mono text-xs">{batch.product_category}</span><span>·</span>{fmtDate(batch.created_at)} by {batch.created_by_name}</span>}
        actions={can.inspect(user) && (confirmDelete
          ? <div className="flex items-center gap-2 animate-fadeUp"><span className="text-sm text-slate-400">Delete {batch.image_count} images?</span><button className="btn-ghost" onClick={() => setConfirmDelete(false)}>Cancel</button><button className="btn bg-fail text-white hover:bg-rose-500" onClick={remove}>Delete</button></div>
          : <>
            {batch.inspecting ? <button className="btn-ghost" disabled><Loader2 size={15} className="animate-spin" />Inspecting…</button>
              : batch.inspected_count < batch.image_count - batch.rejected_count
                ? <button className="btn-primary" onClick={() => runInspection(false)}><ScanSearch size={15} />Run inspection</button>
                : <button className="btn-ghost" onClick={() => runInspection(true)}><RotateCcw size={15} />Re-run inspection</button>}
            <button className="btn-danger" onClick={() => setConfirmDelete(true)} disabled={batch.inspecting} aria-label="Delete batch"><Trash2 size={15} /></button>
          </>)} />

      <div className="mb-5 grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
        {[['Images', batch.image_count, 'text-slate-50'], ['Valid', batch.valid_count, 'text-pass'], ['Warnings', batch.warning_count, 'text-warn'], ['Rejected', batch.rejected_count, 'text-fail'],
          ['Inspected', `${batch.inspected_count}/${batch.image_count - batch.rejected_count}`, 'text-signal'], ['Defects found', batch.defect_count, 'text-fail']].map(([k, v, c]) => (
          <div key={k} className="panel px-4 py-3"><div className="text-[11px] uppercase tracking-wider text-slate-500">{k}</div><div className={`text-2xl font-semibold tabular-nums ${c}`}>{v}</div></div>
        ))}
      </div>
      {batch.disposition && batch.disposition.status !== 'not_inspected' && (
        <div className={`mb-5 flex flex-wrap items-center gap-4 rounded-2xl border px-5 py-3.5 ${DISPOSITION[batch.disposition.status]}`}>
          <div className="flex-1">
            <div className="text-[10px] uppercase tracking-[.2em] opacity-70">Lot disposition</div>
            <div className="font-semibold">{batch.disposition.label}</div>
          </div>
          <div className="text-sm opacity-90">Yield <b>{Math.round(batch.disposition.yield * 100)}%</b> · fail <b>{batch.disposition.fail}</b> · pending <b>{batch.disposition.pending}</b> · critical <b>{batch.disposition.critical}</b></div>
          <Link to={`/app/batches/${batch.id}/report`} className="btn-ghost border-current/30 py-1.5 text-xs"><FileText size={14} />Inspection report</Link>
        </div>
      )}
      {batch.inspecting && (
        <div className="mb-5 panel px-4 py-3 animate-fadeUp">
          <div className="flex justify-between text-xs text-slate-400"><span className="flex items-center gap-2"><Loader2 size={13} className="animate-spin text-signal" />Running defect detection…</span><span className="font-mono">{batch.inspected_count}/{batch.image_count - batch.rejected_count}</span></div>
          <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-ink-700"><div className="h-full rounded-full bg-signal transition-all duration-500" style={{ width: `${(batch.inspected_count / Math.max(1, batch.image_count - batch.rejected_count)) * 100}%` }} /></div>
        </div>
      )}

      <div className="mb-4 flex flex-wrap items-center gap-2">
        {Object.keys(counts).map((f) => (
          <button key={f} onClick={() => setFilter(f)}
            className={`rounded-full px-3 py-1.5 text-xs font-medium capitalize ring-1 transition ${filter === f ? 'bg-slate-100 text-ink-950 ring-slate-100' : 'text-slate-400 ring-ink-600 hover:ring-ink-500 hover:text-slate-200'}`}>
            {f} <span className="opacity-60">{counts[f]}</span>
          </button>
        ))}
        {batch.inspected_count > 0 && (
          <select value={verdict} onChange={(e) => setVerdict(e.target.value)} className="input w-auto py-1.5 text-xs">
            <option value="all">All verdicts</option><option value="defect">Predicted defect</option><option value="pass">Predicted pass</option><option value="none">Not inspected</option>
          </select>
        )}
        {labels.length > 0 && (
          <select value={label} onChange={(e) => setLabel(e.target.value)} className="input w-auto py-1.5 text-xs">
            <option value="all">All labels</option>{labels.map((l) => <option key={l} value={l}>{l.replaceAll('_', ' ')}</option>)}
          </select>
        )}
        <div className="ml-auto flex rounded-xl border border-ink-700 p-1">
          <button onClick={() => setDense(false)} className={`rounded-lg p-1.5 ${!dense ? 'bg-ink-700 text-slate-100' : 'text-slate-500'}`} aria-label="Large grid"><Grid2x2 size={15} /></button>
          <button onClick={() => setDense(true)} className={`rounded-lg p-1.5 ${dense ? 'bg-ink-700 text-slate-100' : 'text-slate-500'}`} aria-label="Dense grid"><Grid3x3 size={15} /></button>
        </div>
      </div>

      {images.length === 0 ? <div className="panel"><EmptyState icon={Layers2} title="No images match these filters" /></div> : (
        <div className={`grid gap-3 ${dense ? 'grid-cols-3 sm:grid-cols-5 lg:grid-cols-8' : 'grid-cols-2 sm:grid-cols-3 lg:grid-cols-5'}`}>
          {images.map((img, i) => (
            <button key={img.id} onClick={() => setOpen(i)}
              className={`group relative overflow-hidden rounded-2xl border bg-ink-900 text-left transition hover:border-signal/50 hover:shadow-glow animate-fadeUp ${img.prediction?.is_defective ? 'border-fail/50' : 'border-ink-700'}`}
              style={{ animationDelay: `${Math.min(i, 20) * 25}ms` }}>
              <div className="relative aspect-square overflow-hidden">
                <AuthImage path={`/images/${img.id}/thumb`} className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105" alt={img.original_filename} />
                <div className="absolute inset-0 bg-gradient-to-t from-ink-950/80 via-transparent to-transparent opacity-0 group-hover:opacity-100 transition-opacity" />
                <Maximize2 size={15} className="absolute right-2.5 top-2.5 text-white opacity-0 group-hover:opacity-100 transition-opacity" />
                <span className={`absolute left-2.5 top-2.5 h-2 w-2 rounded-full ring-2 ring-ink-950 ${img.validation_status === 'valid' ? 'bg-pass' : img.validation_status === 'warning' ? 'bg-warn' : 'bg-fail'}`} />
                {img.prediction?.is_defective && <BoxOverlay regions={img.prediction.regions} thin />}
                {dense && img.prediction && <span className={`absolute bottom-1.5 left-1.5 rounded px-1 font-mono text-[9px] font-semibold ${img.prediction.is_defective ? 'bg-fail text-white' : 'bg-pass/90 text-ink-950'}`}>{Math.round(img.prediction.normalized_score)}</span>}
              </div>
              {!dense && (
                <div className="p-2.5">
                  <div className="truncate text-xs text-slate-300">{img.original_filename}</div>
                  <div className="mt-1.5 flex flex-wrap gap-1">
                    {img.assessment ? <><DecisionBadge assessment={img.assessment} />{img.assessment.defect_type && <span className="chip bg-ink-700/70 text-slate-300 ring-ink-600">{fmtType(img.assessment.defect_type)}</span>}</>
                      : <VerdictBadge prediction={img.prediction} />}
                    <LabelBadge label={img.ground_truth_label} />
                  </div>
                </div>
              )}
            </button>
          ))}
        </div>
      )}

      {open !== null && images[open] && (
        <Lightbox images={images} index={open} onIndex={setOpen} onClose={() => setOpen(null)} onChanged={load} />
      )}
    </>
  )
}

/** Milestone 3: defect type, severity breakdown (brief weights), QC decision and quick review. */
function AssessmentPanel({ img, onChanged }) {
  const a = img.assessment
  const toast = useToast()
  const [busy, setBusy] = useState(false)
  if (a.severity_level === 'none') {
    return <div className="mt-3 flex items-center justify-between rounded-xl border border-pass/25 bg-pass/5 px-4 py-3 text-xs text-slate-300">Quality decision <DecisionBadge assessment={a} size="lg" /></div>
  }
  const parts = [['Size', a.size_score, 30], ['Location', a.location_score, 25], ['Defect type', a.type_score, 25], ['Confidence', a.confidence_score, 20]]
  const review = async (d) => {
    setBusy(true)
    try { await api.review(img.id, d, null); toast(`Marked ${d.toUpperCase()}`); onChanged?.() } catch (e) { toast('Review failed', { type: 'error', desc: e.message }) } finally { setBusy(false) }
  }
  return (
    <div className="mt-3 rounded-xl border border-ink-700 bg-ink-900/70 p-4">
      <div className="flex items-center justify-between">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">Classification & severity</span>
        <SeverityBadge level={a.severity_level} score={a.severity_score} />
      </div>
      <div className="mt-3 text-sm text-slate-100">{fmtType(a.defect_type)} <span className="font-mono text-xs text-slate-400">{a.type_probability != null ? `${Math.round(a.type_probability * 100)}%` : ''}</span></div>
      {a.type_top.length > 1 && <div className="mt-1 text-[11px] text-slate-500">also: {a.type_top.slice(1).map((t) => `${fmtType(t.type)} ${Math.round(t.p * 100)}%`).join(' · ')}</div>}
      <div className="mt-3 space-y-2">
        {parts.map(([k, v, w]) => (
          <div key={k}>
            <div className="flex justify-between text-[11px]"><span className="text-slate-400">{k} <span className="text-slate-600">×{w}%</span></span><span className="font-mono text-slate-200">{Math.round(v)}</span></div>
            <div className="mt-0.5 h-1 rounded-full bg-ink-700"><div className={`h-full rounded-full ${k === 'Confidence' && v < 70 ? 'bg-warn' : 'bg-gradient-to-r from-amber-400 to-fail'}`} style={{ width: `${v}%` }} /></div>
          </div>
        ))}
      </div>
      <div className="mt-3 flex items-center justify-between border-t border-ink-700 pt-3">
        <span className="text-xs text-slate-400">Decision</span><DecisionBadge assessment={a} size="lg" />
      </div>
      <div className="mt-1.5 text-[11px] text-slate-500">{a.action}</div>
      {a.review_status === 'pending' && (
        <div className="mt-3 grid grid-cols-4 gap-1">
          {['pass', 'accept', 'rework', 'reject'].map((d) => <button key={d} disabled={busy} onClick={() => review(d)} className="btn-ghost px-1 py-1.5 font-mono text-[10px] uppercase">{d}</button>)}
        </div>
      )}
      {a.review_note && <div className="mt-2 text-[11px] italic text-slate-400">“{a.review_note}”</div>}
    </div>
  )
}

function Lightbox({ images, index, onIndex, onClose, onChanged }) {
  const img = images[index]
  const hasMask = img.ground_truth_label && img.ground_truth_label !== 'good'
  const [maskOpacity, setMaskOpacity] = useState(0.55)
  const [showMask, setShowMask] = useState(false)
  const [showHeat, setShowHeat] = useState(true)
  const [showBoxes, setShowBoxes] = useState(true)
  const [zoom, setZoom] = useState(1)
  const pred = img.prediction

  const go = useCallback((d) => { onIndex((index + d + images.length) % images.length); setZoom(1) }, [index, images.length, onIndex])

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') onClose()
      else if (e.key === 'ArrowRight') go(1)
      else if (e.key === 'ArrowLeft') go(-1)
      else if (e.key.toLowerCase() === 'm') setShowMask((s) => !s)
      else if (e.key.toLowerCase() === 'h') setShowHeat((s) => !s)
      else if (e.key === '+' || e.key === '=') setZoom((z) => Math.min(4, z + 0.5))
      else if (e.key === '-') setZoom((z) => Math.max(1, z - 0.5))
    }
    window.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => { window.removeEventListener('keydown', onKey); document.body.style.overflow = '' }
  }, [go, onClose])

  return (
    <div data-theme="dark" className="fixed inset-0 z-50 flex flex-col bg-ink-950/95 backdrop-blur-md animate-[fadeUp_.2s_ease-out]" role="dialog" aria-label="Image viewer">
      <div className="flex items-center gap-3 border-b border-ink-700 px-4 py-3">
        <div className="min-w-0 flex-1">
          <div className="truncate text-sm font-medium text-slate-100">{img.original_filename}</div>
          <div className="text-xs text-slate-500">{index + 1} / {images.length}</div>
        </div>
        <div className="hidden sm:flex items-center gap-1 text-[10px] text-slate-500 mr-2"><span className="kbd">←</span><span className="kbd">→</span> navigate <span className="kbd ml-2">H</span> heatmap <span className="kbd ml-2">M</span> mask <span className="kbd ml-2">Esc</span> close</div>
        <button onClick={() => setZoom((z) => Math.max(1, z - 0.5))} className="rounded-lg p-2 text-slate-400 hover:bg-ink-800" aria-label="Zoom out"><ZoomOut size={17} /></button>
        <span className="w-10 text-center font-mono text-xs text-slate-400">{zoom}×</span>
        <button onClick={() => setZoom((z) => Math.min(4, z + 0.5))} className="rounded-lg p-2 text-slate-400 hover:bg-ink-800" aria-label="Zoom in"><ZoomIn size={17} /></button>
        <button onClick={onClose} className="rounded-lg p-2 text-slate-400 hover:bg-ink-800 hover:text-slate-100" aria-label="Close"><X size={19} /></button>
      </div>

      <div className="flex min-h-0 flex-1 flex-col lg:flex-row">
        <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-auto p-4">
          <button onClick={() => go(-1)} className="absolute left-3 z-10 rounded-full border border-ink-600 bg-ink-900/80 p-2.5 text-slate-300 hover:text-white hover:border-signal/50" aria-label="Previous"><ChevronLeft size={20} /></button>
          <div className="relative transition-transform duration-200" style={{ transform: `scale(${zoom})` }}>
            <AuthImage key={img.id} path={`/images/${img.id}/file`} className="max-h-[70vh] max-w-full rounded-xl" alt={img.original_filename} />
            {pred && showHeat && <AuthImage key={`h${img.id}`} path={`/images/${img.id}/heatmap`} className="pointer-events-none absolute inset-0 h-full w-full rounded-xl" />}
            {pred && showBoxes && pred.is_defective && <BoxOverlay regions={pred.regions} labels />}
            {hasMask && showMask && <MaskOverlay key={`m${img.id}`} imageId={img.id} opacity={maskOpacity} />}
          </div>
          <button onClick={() => go(1)} className="absolute right-3 z-10 rounded-full border border-ink-600 bg-ink-900/80 p-2.5 text-slate-300 hover:text-white hover:border-signal/50" aria-label="Next"><ChevronRight size={20} /></button>
        </div>

        <aside className="w-full shrink-0 overflow-y-auto border-t border-ink-700 p-5 lg:w-80 lg:border-l lg:border-t-0">
          <div className="flex flex-wrap gap-1.5"><ValidationBadge status={img.validation_status} /><LabelBadge label={img.ground_truth_label} /></div>

          {pred ? (
            <div className={`mt-5 rounded-xl border p-4 ${pred.is_defective ? 'border-fail/40 bg-fail/5' : 'border-pass/30 bg-pass/5'}`}>
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium uppercase tracking-wider text-slate-400">Detection result</span>
                <VerdictBadge prediction={pred} size="lg" />
              </div>
              <div className="mt-2 flex justify-center"><ScoreGauge value={pred.normalized_score} size={180} /></div>
              <div className="mt-1 text-center text-[11px] text-slate-500">anomaly score · threshold at 50</div>
              <div className="mt-4 rounded-lg border border-ink-700 bg-ink-950/60 p-3 text-[11px] text-slate-400">
                <div className="mb-2 font-medium text-slate-200">What the model found</div>
                <div className="flex items-center gap-2"><span className="h-3 w-3 rounded-sm bg-gradient-to-br from-yellow-300 to-fail" />Red/yellow = model evidence; hotter means more abnormal</div>
                <div className="mt-1.5 flex items-center gap-2"><span className="h-3 w-3 rounded-sm border-2 border-fail" />Dashed box = detected region</div>
                {hasMask && <div className="mt-1.5 flex items-center gap-2"><span className="h-3 w-3 rounded-sm bg-fail/70" />Striped overlay = reference defect mask</div>}
              </div>
              <label className="mt-3 flex items-center justify-between text-xs text-slate-300">Anomaly heatmap <span className="kbd">H</span>
                <input type="checkbox" className="h-4 w-4 accent-cyan-400" checked={showHeat} onChange={(e) => setShowHeat(e.target.checked)} /></label>
              {pred.is_defective && <label className="mt-2 flex items-center justify-between text-xs text-slate-300">Detected region boxes
                <input type="checkbox" className="h-4 w-4 accent-rose-400" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} /></label>}
              {pred.regions.length > 0 && (
                <ul className="mt-3 space-y-1.5 text-xs">
                  {pred.regions.map((r, i) => (
                    <li key={i} className="flex items-center justify-between rounded-lg bg-ink-900/70 px-2.5 py-1.5">
                      <span className="font-mono text-fail">R{i + 1}</span>
                      <span className="text-slate-400">{(r.area * 100).toFixed(2)}% of part</span>
                      <span className="font-mono text-slate-200">peak {Math.round(r.peak)}</span>
                    </li>
                  ))}
                </ul>
              )}
              {img.ground_truth_label && (
                <div className="mt-3 text-[11px] text-slate-500">
                  Ground truth: <span className="text-slate-300">{img.ground_truth_label}</span> ·{' '}
                  {(img.ground_truth_label !== 'good') === pred.is_defective ? <span className="text-pass">model agrees</span> : <span className="text-warn">model disagrees</span>}
                </div>
              )}
              <div className="mt-2 font-mono text-[10px] text-slate-600">{pred.model_version} · {pred.inference_ms} ms</div>
            </div>
          ) : (
            <div className="mt-5 rounded-xl border border-dashed border-ink-600 p-4 text-xs text-slate-500">Not inspected yet. Run inspection on this batch to get a verdict and heatmap.</div>
          )}
          {img.assessment && <AssessmentPanel img={img} onChanged={onChanged} />}
          <Link to={`/app/processing?batch=${img.batch_id}&image=${img.id}`} className="btn-ghost mt-3 w-full py-2 text-xs"><SlidersHorizontal size={13} />Open in Processing Lab</Link>

          {hasMask && (
            <div className="mt-5 rounded-xl border border-ink-700 bg-ink-900 p-4">
              <div className="flex items-center justify-between">
                <span className="text-xs font-medium text-slate-200">Defect mask overlay</span>
                <button onClick={() => setShowMask((s) => !s)} role="switch" aria-checked={showMask}
                  className={`relative h-5 w-9 rounded-full transition ${showMask ? 'bg-signal' : 'bg-ink-600'}`}>
                  <span className={`absolute top-0.5 h-4 w-4 rounded-full bg-white transition-all ${showMask ? 'left-[18px]' : 'left-0.5'}`} />
                </button>
              </div>
              <input type="range" min="0.1" max="1" step="0.05" value={maskOpacity} disabled={!showMask}
                onChange={(e) => setMaskOpacity(Number(e.target.value))} className="mt-3 w-full accent-cyan-400" aria-label="Mask opacity" />
              <p className="mt-1 text-[11px] text-slate-500">Ground-truth pixels from MVTec AD</p>
            </div>
          )}

          <dl className="mt-5 grid grid-cols-2 gap-x-4 gap-y-4 text-sm">
            <Info k="Resolution" v={`${img.width}×${img.height}`} />
            <Info k="Channels" v={img.channels} />
            <Info k="File size" v={fmtBytes(img.file_size)} />
            <Info k="Inspection" v={<span className="capitalize">{img.inspection_status}</span>} />
          </dl>

          <div className="mt-6 text-[11px] uppercase tracking-wider text-slate-500">Image quality</div>
          <div className="mt-3 space-y-3">
            <Meter k="Sharpness" v={img.blur_score} max={300} good={(v) => v >= 8} />
            <Meter k="Brightness" v={img.brightness} max={255} good={(v) => v >= 30 && v <= 225} />
            <Meter k="Contrast" v={img.contrast} max={128} good={(v) => v >= 2} />
          </div>

          {img.validation_messages.length > 0 && (
            <ul className="mt-5 space-y-1.5 rounded-xl border border-warn/30 bg-warn/5 p-3 text-xs text-amber-200">
              {img.validation_messages.map((m) => <li key={m}>• {m}</li>)}
            </ul>
          )}
          <div className="mt-6 text-xs text-slate-500">Captured {fmtDate(img.created_at)}</div>
        </aside>
      </div>
    </div>
  )
}

/** Predicted defect regions as boxes (coordinates are 0–1 relative to the image). */
function BoxOverlay({ regions, thin = false, labels = false }) {
  return (
    <svg className="pointer-events-none absolute inset-0 h-full w-full" viewBox="0 0 100 100" preserveAspectRatio="none">
      {regions.map((r, i) => (
        <g key={i}>
          <rect x={r.x * 100} y={r.y * 100} width={r.w * 100} height={r.h * 100} fill="none" stroke="#F43F5E"
            vectorEffect="non-scaling-stroke" strokeWidth={thin ? 1.5 : 2} strokeDasharray={thin ? undefined : '6 3'} />
          {labels && <text x={r.x * 100 + 0.5} y={Math.max(3, r.y * 100 - 1)} fontSize="3" fill="#FDA4AF" fontFamily="JetBrains Mono, monospace">R{i + 1} · {Math.round(r.peak)}</text>}
        </g>
      ))}
    </svg>
  )
}

/** Paints the white pixels of the ground-truth mask in signal red over the image. */
function MaskOverlay({ imageId, opacity }) {
  const [url, setUrl] = useState(null)
  useEffect(() => {
    let u
    let alive = true
    api.blob(`/images/${imageId}/mask`).then((b) => { u = URL.createObjectURL(b); if (alive) setUrl(u) }).catch(() => {})
    return () => { alive = false; if (u) URL.revokeObjectURL(u) }
  }, [imageId])
  if (!url) return null
  const mask = { maskImage: `url(${url})`, maskMode: 'luminance', maskSize: '100% 100%', WebkitMaskImage: `url(${url})`, WebkitMaskSize: '100% 100%' }
  return (
    <div className="pointer-events-none absolute inset-0 rounded-xl transition-opacity"
      style={{ ...mask, opacity, background: 'repeating-linear-gradient(135deg, #F43F5E 0 6px, #FB7185 6px 9px)' }} />
  )
}

const Info = ({ k, v }) => (
  <div><dt className="text-[11px] uppercase tracking-wider text-slate-500">{k}</dt><dd className="mt-0.5 font-mono text-slate-200">{v}</dd></div>
)

function Meter({ k, v, max, good }) {
  const ok = good(v)
  return (
    <div>
      <div className="flex justify-between text-xs"><span className="text-slate-400">{k}</span><span className={`font-mono ${ok ? 'text-slate-200' : 'text-warn'}`}>{v}</span></div>
      <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-ink-700">
        <div className={`h-full rounded-full ${ok ? 'bg-signal' : 'bg-warn'}`} style={{ width: `${Math.min(100, (v / max) * 100)}%` }} />
      </div>
    </div>
  )
}
