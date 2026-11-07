import { useCallback, useEffect, useState } from 'react'
import { Bar, BarChart, CartesianGrid, Legend, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { CheckCircle2, Cpu, Loader2, Play, RefreshCw, X } from 'lucide-react'
import { api } from '../api'
import { can, useAuth } from '../auth.jsx'
import { useToast } from '../components/Toast.jsx'
import { AuthImage, ErrorNote, PageHeader, Skeleton, pct } from '../components/ui.jsx'
import { useAxis, useChartTheme } from '../theme.jsx'


export default function Models() {
  const { user } = useAuth()
  const toast = useToast()
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [open, setOpen] = useState(null)

  const load = useCallback(() => api.models().then(setData).catch((e) => setError(e.message)), [])
  useEffect(() => { load() }, [load])
  // Poll while anything is training
  useEffect(() => {
    if (!data?.models.some((m) => m.training?.state === 'running')) return
    const t = setInterval(load, 1500)
    return () => clearInterval(t)
  }, [data, load])

  const train = async (c) => {
    try { await api.trainModel(c); toast('Training started', { desc: `${c} · PatchCore ResNet-18`, type: 'info' }); load() }
    catch (e) { toast('Could not start training', { type: 'error', desc: e.message }) }
  }

  const trained = data?.models.filter((m) => m.trained) || []
  const mean = (k) => trained.length ? trained.reduce((s, m) => s + (m[k] || 0), 0) / trained.length : null

  return (
    <>
      <PageHeader eyebrow="Analyse" title="Defect detection models"
        desc="One PatchCore model per product. Each learns what a defect-free part looks like from good images only, then flags and outlines anything that differs. It's evaluated on the MVTec AD test split."
        actions={<button className="btn-ghost" onClick={load}><RefreshCw size={15} />Refresh</button>} />
      <ErrorNote error={error} />

      <div className="mb-5 grid grid-cols-2 gap-3 md:grid-cols-5">
        {[['Models trained', data ? `${trained.length} / ${data.models.length}` : '—'], ['Mean image AUROC', pct(mean('image_auroc'))],
          ['Mean pixel AUROC', pct(mean('pixel_auroc'))], ['Mean F1', pct(mean('f1'))], ['Mean latency', mean('ms_per_image') ? `${mean('ms_per_image').toFixed(0)} ms` : '—']].map(([k, v]) => (
          <div key={k} className="panel px-4 py-3"><div className="text-[11px] uppercase tracking-wider text-slate-500">{k}</div><div className="text-2xl font-semibold tabular-nums text-slate-50">{v}</div></div>
        ))}
      </div>

      {!data ? (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">{[...Array(6)].map((_, i) => <Skeleton key={i} className="h-48 rounded-2xl" />)}</div>
      ) : (
        <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
          {data.models.map((m, i) => (
            <ModelCard key={m.category} m={m} delay={i * 30} busy={data.busy} canTrain={can.inspect(user)}
              onTrain={() => train(m.category)} onOpen={() => m.trained && setOpen(m.category)} />
          ))}
        </div>
      )}
      {open && <ModelDrawer category={open} onClose={() => setOpen(null)} />}
    </>
  )
}

function ModelCard({ m, delay, busy, canTrain, onTrain, onOpen }) {
  const running = m.training?.state === 'running'
  const failed = m.training?.state === 'failed'
  return (
    <div className={`panel spotlight overflow-hidden animate-fadeUp ${m.trained ? 'hover:border-signal/40 cursor-pointer hover:-translate-y-0.5 hover:shadow-lift' : ''} transition-all duration-300`} style={{ animationDelay: `${delay}ms` }}
      onClick={onOpen} role={m.trained ? 'button' : undefined} tabIndex={m.trained ? 0 : undefined} onKeyDown={(e) => e.key === 'Enter' && onOpen()}>
      <div className="flex items-center gap-3 p-4">
        <AuthImage path={`/dataset/${m.category}/preview?kind=defect`} className="h-12 w-12 rounded-xl object-cover ring-1 ring-ink-600" />
        <div className="min-w-0 flex-1">
          <div className="font-mono text-sm font-medium text-slate-100">{m.category}</div>
          <div className="text-xs text-slate-500">{m.trained ? `${m.memory_bank?.toLocaleString()} memory patches · ${m.n_train} train images` : 'Not trained yet'}</div>
        </div>
        {m.trained && !running ? <span className="chip bg-pass/10 text-pass ring-pass/25"><CheckCircle2 size={11} />ready</span>
          : running ? <span className="chip bg-signal/10 text-signal ring-signal/25"><Loader2 size={11} className="animate-spin" />training</span>
            : <span className="chip bg-ink-700 text-slate-400 ring-ink-600">untrained</span>}
      </div>

      {running ? (
        <div className="px-4 pb-4">
          <div className="flex justify-between text-xs text-slate-400 mb-1.5"><span className="truncate">{m.training.message}</span><span className="font-mono">{Math.round(m.training.progress * 100)}%</span></div>
          <div className="h-1.5 overflow-hidden rounded-full bg-ink-700"><div className="h-full rounded-full bg-signal transition-all duration-500" style={{ width: `${m.training.progress * 100}%` }} /></div>
        </div>
      ) : m.trained ? (
        <div className="grid grid-cols-4 border-t border-ink-700 text-center">
          {[['Img AUROC', m.image_auroc], ['Pix AUROC', m.pixel_auroc], ['F1', m.f1], ['Recall', m.recall]].map(([k, v]) => (
            <div key={k} className="py-3 border-r border-ink-700 last:border-r-0">
              <div className={`text-sm font-semibold tabular-nums ${v >= 0.95 ? 'text-pass' : v >= 0.85 ? 'text-slate-100' : 'text-warn'}`}>{pct(v)}</div>
              <div className="text-[10px] uppercase tracking-wider text-slate-500">{k}</div>
            </div>
          ))}
        </div>
      ) : (
        <div className="px-4 pb-4">
          {failed && <div className="mb-2 text-xs text-fail">Last run failed: {m.training.message}</div>}
          {canTrain && <button className="btn-primary w-full py-2" disabled={busy} onClick={(e) => { e.stopPropagation(); onTrain() }}><Play size={14} />Train model</button>}
        </div>
      )}
    </div>
  )
}

function ModelDrawer({ category, onClose }) {
  const c = useChartTheme()
  const axis = useAxis()
  const [d, setD] = useState(null)
  const [cm, setCm] = useState(null)
  useEffect(() => { api.model(category).then(setD); api.classifierMetrics(category).then(setCm).catch(() => setCm(null)) }, [category])
  useEffect(() => {
    const k = (e) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', k); return () => window.removeEventListener('keydown', k)
  }, [onClose])
  const m = d?.metrics

  // Histogram of test scores, good vs defective, with the decision threshold
  let hist = []
  if (m) {
    const all = [...m.score_distribution.good, ...m.score_distribution.defective]
    const lo = Math.min(...all), hi = Math.max(...all), n = 24, w = (hi - lo) / n || 1
    hist = [...Array(n)].map((_, i) => ({ x: +(lo + w * (i + 0.5)).toFixed(3), good: 0, defective: 0 }))
    const put = (arr, key) => arr.forEach((s) => { hist[Math.min(n - 1, Math.floor((s - lo) / w))][key] += 1 })
    put(m.score_distribution.good, 'good'); put(m.score_distribution.defective, 'defective')
  }
  const conf = m?.confusion

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div className="absolute inset-0 bg-black/60 backdrop-blur-sm" onClick={onClose} />
      <aside className="relative h-full w-full max-w-2xl overflow-y-auto border-l border-ink-700 bg-ink-900 p-6 animate-[fadeUp_.25s_ease-out]">
        <div className="flex items-start justify-between">
          <div>
            <div className="text-[11px] font-mono uppercase tracking-[.2em] text-signal">Model report</div>
            <h2 className="mt-1 font-mono text-2xl font-semibold">{category}</h2>
            {m && <div className="mt-1 text-xs text-slate-500">{m.model_version} · {m.backbone} · trained {new Date(m.trained_at).toLocaleString()}</div>}
          </div>
          <button onClick={onClose} className="rounded-lg p-2 text-slate-400 hover:bg-ink-800" aria-label="Close"><X size={18} /></button>
        </div>
        {!m ? <Skeleton className="mt-6 h-96" /> : (<>
          <div className="mt-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
            {[['Image AUROC', m.image_auroc], ['Pixel AUROC', m.pixel_auroc], ['Avg precision', m.average_precision], ['F1 score', m.f1],
              ['Precision', m.precision], ['Recall', m.recall], ['Accuracy', m.accuracy], ['False-alarm rate', m.false_positive_rate]].map(([k, v]) => (
              <div key={k} className="rounded-xl bg-ink-800 px-3 py-2.5"><div className="text-[10px] uppercase tracking-wider text-slate-500">{k}</div><div className="text-lg font-semibold tabular-nums text-slate-50">{pct(v)}</div></div>
            ))}
          </div>

          <h3 className="mt-7 text-sm font-semibold">Anomaly score distribution (test split)</h3>
          <p className="text-xs text-slate-500">The dashed line is the threshold, calibrated on held-out good images only. Good parts should fall to its left.</p>
          <div className="mt-3 h-56 -ml-3">
            <ResponsiveContainer>
              <BarChart data={hist} barCategoryGap={1}>
                <CartesianGrid stroke={c.grid} vertical={false} />
                <XAxis dataKey="x" {...axis} />
                <YAxis allowDecimals={false} {...axis} width={30} />
                <Tooltip {...c.tooltip} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="good" stackId="a" fill="#38BDF8" name="good" />
                <Bar dataKey="defective" stackId="a" fill="#E879F9" name="defective" radius={[3, 3, 0, 0]} />
                <ReferenceLine x={hist.reduce((b, h) => (Math.abs(h.x - m.image_threshold) < Math.abs(b - m.image_threshold) ? h.x : b), hist[0]?.x)} stroke={c.ref} strokeDasharray="4 3" label={{ value: 'threshold', fill: c.muted, fontSize: 10, position: 'top' }} />
              </BarChart>
            </ResponsiveContainer>
          </div>

          <div className="mt-7 grid gap-5 sm:grid-cols-2">
            <div>
              <h3 className="text-sm font-semibold">Confusion matrix</h3>
              <div className="mt-3 grid grid-cols-[auto_1fr_1fr] gap-1.5 text-center text-xs">
                <div /><div className="text-slate-500">pred. good</div><div className="text-slate-500">pred. defect</div>
                <div className="pr-2 text-right text-slate-500 self-center">actual good</div>
                <div className="rounded-lg bg-pass/15 py-3 text-lg font-semibold text-pass">{conf.tn}</div>
                <div className="rounded-lg bg-warn/10 py-3 text-lg font-semibold text-warn">{conf.fp}</div>
                <div className="pr-2 text-right text-slate-500 self-center">actual defect</div>
                <div className="rounded-lg bg-fail/15 py-3 text-lg font-semibold text-fail">{conf.fn}</div>
                <div className="rounded-lg bg-pass/15 py-3 text-lg font-semibold text-pass">{conf.tp}</div>
              </div>
            </div>
            <div>
              <h3 className="text-sm font-semibold">Detection rate by defect type</h3>
              <ul className="mt-3 space-y-2">
                {Object.entries(m.per_defect_type).filter(([t]) => t !== 'good').map(([t, v]) => (
                  <li key={t}>
                    <div className="flex justify-between text-xs"><span className="text-slate-300">{t.replaceAll('_', ' ')}</span><span className="text-slate-500">{v.detected}/{v.n}</span></div>
                    <div className="mt-1 h-1.5 rounded-full bg-ink-700"><div className={`h-full rounded-full ${v.rate >= 0.9 ? 'bg-pass' : v.rate >= 0.7 ? 'bg-warn' : 'bg-fail'}`} style={{ width: `${v.rate * 100}%` }} /></div>
                  </li>
                ))}
              </ul>
            </div>
          </div>

          <div className="mt-7 grid grid-cols-2 gap-3 text-xs sm:grid-cols-4">
            {[['Train images', m.n_train], ['Held-out good', m.n_heldout], ['Test images', m.n_test], ['Memory bank', m.memory_bank?.toLocaleString()],
              ['Train time', `${m.train_seconds}s`], ['Latency', `${m.ms_per_image} ms`], ['Image threshold', m.image_threshold], ['Oracle best F1', pct(m.oracle_best_f1)]].map(([k, v]) => (
              <div key={k} className="rounded-lg border border-ink-700 px-3 py-2"><div className="text-slate-500">{k}</div><div className="font-mono text-slate-200">{v}</div></div>
            ))}
          </div>
          {cm && (
            <div className="mt-8 border-t border-ink-700 pt-6">
              <div className="text-[11px] font-mono uppercase tracking-[.2em] text-fuchsia-300">Defect type classifier</div>
              <p className="mt-1 text-xs text-slate-500">{cm.version} · {cm.n_samples} labelled defect images · {cm.folds}-fold cross-validation, so every image is scored by a model that never saw it</p>
              <div className="mt-4 grid grid-cols-2 gap-3 sm:grid-cols-4">
                {[['CV accuracy', cm.accuracy], ['Macro F1', cm.macro_f1], ['Confident share', cm.share_confident], ['Accuracy if confident', cm.accuracy_when_confident]].map(([k, v]) => (
                  <div key={k} className="rounded-xl bg-ink-800 px-3 py-2.5"><div className="text-[10px] uppercase tracking-wider text-slate-500">{k}</div><div className="text-lg font-semibold tabular-nums text-slate-50">{pct(v)}</div></div>
                ))}
              </div>
              <div className="mt-5 overflow-x-auto">
                <table className="text-[11px]">
                  <thead><tr><th className="pr-2 text-left font-normal text-slate-500">true ↓ / predicted →</th>{cm.classes.map((c) => <th key={c} className="px-1 font-normal text-slate-500"><div className="max-w-[64px] truncate" title={c}>{c.replaceAll('_', ' ')}</div></th>)}<th className="pl-2 font-normal text-slate-500">recall</th></tr></thead>
                  <tbody>{cm.classes.map((c, i) => {
                    const row = cm.confusion[i]; const tot = row.reduce((s, x) => s + x, 0) || 1
                    return (
                      <tr key={c}>
                        <td className="pr-2 text-slate-300">{c.replaceAll('_', ' ')}</td>
                        {row.map((v, j) => <td key={j} className="p-0.5"><div className={`grid h-7 min-w-[36px] place-items-center rounded ${i === j ? 'text-ink-950' : 'text-slate-200'}`}
                          style={{ background: v ? (i === j ? `rgba(52,211,153,${0.3 + 0.7 * v / tot})` : `rgba(244,63,94,${0.2 + 0.8 * v / tot})`) : 'rgb(var(--ink-800))' }}>{v || ''}</div></td>)}
                        <td className="pl-2 font-mono text-slate-300">{pct(cm.per_class[c].recall, 0)}</td>
                      </tr>
                    )
                  })}</tbody>
                </table>
              </div>
            </div>
          )}
          <p className="mt-4 flex gap-2 text-xs text-slate-500"><Cpu size={14} className="shrink-0" />“Oracle best F1” uses test labels to pick the threshold, so it's shown for reference only. Every other metric uses the threshold calibrated without seeing a single defect.</p>
        </>)}
      </aside>
    </div>
  )
}
