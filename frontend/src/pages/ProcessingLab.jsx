import { useEffect, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { ArrowRight, Images, SlidersHorizontal, Wand2 } from 'lucide-react'
import { api } from '../api'
import { AuthImage, EmptyState, ErrorNote, PageHeader, Skeleton } from '../components/ui.jsx'

const DENOISE = [['none', 'None'], ['median', 'Median 3×3'], ['gaussian', 'Gaussian σ1'], ['bilateral', 'Bilateral (edge-preserving)'], ['nlmeans', 'Non-local means']]
const ENHANCE = [['none', 'None'], ['clahe', 'CLAHE (adaptive)'], ['equalize', 'Histogram equalisation'], ['gamma', 'Gamma correction']]
const FEATURES = [['brightness', 'Brightness'], ['contrast', 'Contrast'], ['sharpness', 'Sharpness'], ['noise_sigma', 'Noise σ'],
  ['entropy', 'Entropy'], ['edge_density', 'Edge density'], ['gradient_mean', 'Gradient energy'], ['colorfulness', 'Colourfulness'], ['dynamic_range', 'Dynamic range']]

export default function ProcessingLab() {
  const [params, setParams] = useSearchParams()
  const [batches, setBatches] = useState([])
  const [batchId, setBatchId] = useState(params.get('batch') || '')
  const [images, setImages] = useState([])
  const [imageId, setImageId] = useState(params.get('image') || '')
  const [cfg, setCfg] = useState({ resize: 512, denoise: 'bilateral', enhance: 'clahe', sharpen: false, clahe_clip: 2, gamma: 1.2 })
  const [result, setResult] = useState(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [stage, setStage] = useState(0)

  useEffect(() => { api.batches({ limit: 100 }).then((b) => { setBatches(b); if (!batchId && b[0]) setBatchId(String(b[0].id)) }) }, [])
  useEffect(() => {
    if (!batchId) return
    api.batch(batchId).then((b) => {
      const ok = b.images.filter((i) => i.validation_status !== 'rejected')
      setImages(ok)
      if (!ok.find((i) => String(i.id) === imageId)) setImageId(ok[0] ? String(ok[0].id) : '')
    })
  }, [batchId])

  const run = async () => {
    if (!imageId) return
    setBusy(true); setError('')
    try {
      const r = await api.pipeline(imageId, cfg)
      setResult(r); setStage(r.stages.length - 2)
      setParams({ batch: batchId, image: imageId }, { replace: true })
    } catch (e) { setError(e.message) } finally { setBusy(false) }
  }
  useEffect(() => { if (imageId) run() }, [imageId]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <>
      <PageHeader eyebrow="Analyse" title="Processing lab"
        desc="Try the image preprocessing pipeline (resize, noise removal, enhancement and sharpening) on any stored image. You'll see every stage and how the image's measurable features change." />
      <div className="grid gap-5 xl:grid-cols-[320px_1fr]">
        <div className="panel-pad h-fit space-y-4 xl:sticky xl:top-24">
          <div><label className="label">Batch</label>
            <select className="input" value={batchId} onChange={(e) => setBatchId(e.target.value)}>
              {batches.map((b) => <option key={b.id} value={b.id}>#{b.id} · {b.name}</option>)}
            </select></div>
          {images.length > 0 && (
            <div>
              <label className="label">Image</label>
              <div className="grid max-h-40 grid-cols-5 gap-1.5 overflow-y-auto pr-1">
                {images.slice(0, 60).map((i) => (
                  <button key={i.id} onClick={() => setImageId(String(i.id))} className={`overflow-hidden rounded-md ring-2 ${String(i.id) === imageId ? 'ring-signal' : 'ring-transparent'}`}>
                    <AuthImage path={`/images/${i.id}/thumb`} className="aspect-square w-full object-cover" />
                  </button>
                ))}
              </div>
            </div>
          )}
          <div className="space-y-3 border-t border-ink-700 pt-4">
            <div><div className="flex justify-between"><span className="label">Resize (longest side)</span><span className="font-mono text-xs text-signal">{cfg.resize || 'off'}</span></div>
              <input type="range" min="0" max="1024" step="64" value={cfg.resize} onChange={(e) => setCfg({ ...cfg, resize: +e.target.value })} className="w-full accent-cyan-400" /></div>
            <div><label className="label">Noise removal</label>
              <select className="input" value={cfg.denoise} onChange={(e) => setCfg({ ...cfg, denoise: e.target.value })}>{DENOISE.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></div>
            <div><label className="label">Enhancement</label>
              <select className="input" value={cfg.enhance} onChange={(e) => setCfg({ ...cfg, enhance: e.target.value })}>{ENHANCE.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></div>
            {cfg.enhance === 'clahe' && <div><div className="flex justify-between"><span className="label">CLAHE clip limit</span><span className="font-mono text-xs text-signal">{cfg.clahe_clip}</span></div>
              <input type="range" min="1" max="6" step="0.5" value={cfg.clahe_clip} onChange={(e) => setCfg({ ...cfg, clahe_clip: +e.target.value })} className="w-full accent-cyan-400" /></div>}
            {cfg.enhance === 'gamma' && <div><div className="flex justify-between"><span className="label">Gamma</span><span className="font-mono text-xs text-signal">{cfg.gamma}</span></div>
              <input type="range" min="0.4" max="2.5" step="0.1" value={cfg.gamma} onChange={(e) => setCfg({ ...cfg, gamma: +e.target.value })} className="w-full accent-cyan-400" /></div>}
            <label className="flex cursor-pointer items-center justify-between text-sm text-slate-300">Unsharp-mask sharpening
              <input type="checkbox" checked={cfg.sharpen} onChange={(e) => setCfg({ ...cfg, sharpen: e.target.checked })} className="h-4 w-4 accent-cyan-400" /></label>
          </div>
          <ErrorNote error={error} />
          <button className="btn-primary w-full py-2.5" onClick={run} disabled={busy || !imageId}>
            {busy ? <><span className="h-4 w-4 animate-spin rounded-full border-2 border-ink-950/30 border-t-ink-950" />Processing…</> : <><Wand2 size={15} />Run pipeline</>}
          </button>
        </div>

        <div className="min-w-0 space-y-5">
          {!result ? (busy ? <Skeleton className="h-[480px] rounded-2xl" /> : <div className="panel"><EmptyState icon={Images} title="Pick an image to process" /></div>) : (<>
            <div className="panel overflow-hidden">
              <div className="flex gap-1 overflow-x-auto border-b border-ink-700 p-2">
                {result.stages.map((s, i) => (
                  <button key={s.name} onClick={() => setStage(i)}
                    className={`flex shrink-0 items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs transition ${stage === i ? 'bg-signal/10 text-signal' : 'text-slate-400 hover:text-slate-200'}`}>
                    <span className="font-mono opacity-60">{i + 1}</span>{s.name}{i < result.stages.length - 1 && <ArrowRight size={11} className="opacity-30" />}
                  </button>
                ))}
              </div>
              <div className="grid gap-px bg-ink-700 md:grid-cols-2">
                <figure className="bg-ink-950 p-3"><img src={result.stages[0].image} alt="original" className="mx-auto max-h-[420px] rounded-lg" />
                  <figcaption className="mt-2 text-center text-xs text-slate-500">original · {result.stages[0].width}×{result.stages[0].height}</figcaption></figure>
                <figure className="bg-ink-950 p-3"><img src={result.stages[stage].image} alt={result.stages[stage].name} className="mx-auto max-h-[420px] rounded-lg" />
                  <figcaption className="mt-2 text-center text-xs text-signal">{result.stages[stage].name} · {result.stages[stage].width}×{result.stages[stage].height}</figcaption></figure>
              </div>
            </div>

            <div className="panel-pad">
              <h2 className="flex items-center gap-2 text-sm font-semibold"><SlidersHorizontal size={15} className="text-signal" />Feature extraction: before vs after</h2>
              <div className="mt-4 overflow-x-auto">
                <table className="table-base min-w-[520px]">
                  <thead><tr><th>Feature</th><th className="text-right">Original</th><th className="text-right">Processed</th><th className="text-right">Change</th></tr></thead>
                  <tbody>
                    {FEATURES.map(([k, l]) => {
                      const a = result.features_before[k], b = result.features_after[k]
                      const d = a ? ((b - a) / Math.abs(a)) * 100 : 0
                      return (
                        <tr key={k}>
                          <td className="text-slate-300">{l}</td>
                          <td className="text-right font-mono text-slate-400">{a}</td>
                          <td className="text-right font-mono text-slate-100">{b}</td>
                          <td className={`text-right font-mono text-xs ${Math.abs(d) < 1 ? 'text-slate-500' : d > 0 ? 'text-signal' : 'text-amber-300'}`}>{d > 0 ? '+' : ''}{d.toFixed(1)}%</td>
                        </tr>
                      )
                    })}
                  </tbody>
                </table>
              </div>
              <div className="mt-5 grid gap-4 sm:grid-cols-2">
                {[['Original histogram', result.features_before.histogram16, 'rgb(var(--slate-500))'], ['Processed histogram', result.features_after.histogram16, 'rgb(var(--signal))']].map(([t, h, c]) => (
                  <div key={t}>
                    <div className="mb-2 text-xs text-slate-500">{t}</div>
                    <div className="flex h-20 items-end gap-0.5">{h.map((v, i) => <div key={i} className="flex-1 rounded-t" style={{ height: `${(v / Math.max(...h)) * 100}%`, background: c }} />)}</div>
                  </div>
                ))}
              </div>
            </div>
          </>)}
        </div>
      </div>
    </>
  )
}
