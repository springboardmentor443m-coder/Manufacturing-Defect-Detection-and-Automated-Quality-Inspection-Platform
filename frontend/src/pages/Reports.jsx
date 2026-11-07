import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, ResponsiveContainer, Tooltip, XAxis } from 'recharts'
import { AlertTriangle, CheckCircle2, Download, FileBarChart, Info, Printer, XCircle } from 'lucide-react'
import { api } from '../api'
import { useToast } from '../components/Toast.jsx'
import { EmptyState, ErrorNote, PageHeader, Skeleton, pct } from '../components/ui.jsx'
import { useAxis, useChartTheme } from '../theme.jsx'

const REC = { critical: [XCircle, 'border-fail/30 bg-fail/10 text-rose-200', 'text-fail'], warning: [AlertTriangle, 'border-warn/30 bg-warn/10 text-amber-100', 'text-warn'],
  info: [Info, 'border-signal/25 bg-signal/5 text-slate-200', 'text-signal'], ok: [CheckCircle2, 'border-pass/30 bg-pass/10 text-emerald-100', 'text-pass'] }

export default function Reports() {
  const c = useChartTheme()
  const axis = useAxis()
  const toast = useToast()
  const [batches, setBatches] = useState([])
  const [cats, setCats] = useState([])
  const [scope, setScope] = useState({ kind: 'all', value: '' })
  const [r, setR] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => {
    api.batches({ limit: 200 }).then((b) => { setBatches(b); setCats([...new Set(b.map((x) => x.product_category))].sort()) })
  }, [])
  const params = scope.kind === 'batch' ? { batch_id: scope.value } : scope.kind === 'category' ? { category: scope.value } : {}
  useEffect(() => {
    if (scope.kind !== 'all' && !scope.value) return
    setR(null); setError('')
    api.qualityReport(params).then(setR).catch((e) => setError(e.message))
  }, [scope.kind, scope.value]) // eslint-disable-line react-hooks/exhaustive-deps

  const download = async () => {
    try {
      const blob = await api.qualityCsv(params)
      const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: `quality_report_${scope.value || 'all'}.csv` })
      a.click(); URL.revokeObjectURL(a.href)
    } catch (e) { toast('Export failed', { type: 'error', desc: e.message }) }
  }

  return (
    <>
      <PageHeader eyebrow="Monitor" title="Image quality report"
        desc="Statistics for every image in the chosen scope: sharpness, exposure, noise, texture and detection results, plus unusual images and recommended actions."
        actions={<>
          <button className="btn-ghost" onClick={() => window.print()}><Printer size={15} />Print</button>
          <button className="btn-primary" onClick={download} disabled={!r}><Download size={15} />Export CSV</button>
        </>} />

      <div className="mb-5 flex flex-wrap gap-3">
        <div className="flex rounded-xl border border-ink-700 bg-ink-900 p-1">
          {[['all', 'All images'], ['category', 'By product'], ['batch', 'By batch']].map(([k, l]) => (
            <button key={k} onClick={() => setScope({ kind: k, value: k === 'category' ? cats[0] || '' : k === 'batch' ? String(batches[0]?.id || '') : '' })}
              className={`rounded-lg px-3 py-1.5 text-sm ${scope.kind === k ? 'bg-ink-700 text-slate-50' : 'text-slate-400 hover:text-slate-200'}`}>{l}</button>
          ))}
        </div>
        {scope.kind === 'category' && <select className="input w-auto font-mono" value={scope.value} onChange={(e) => setScope({ ...scope, value: e.target.value })}>{cats.map((c) => <option key={c}>{c}</option>)}</select>}
        {scope.kind === 'batch' && <select className="input w-auto" value={scope.value} onChange={(e) => setScope({ ...scope, value: e.target.value })}>{batches.map((b) => <option key={b.id} value={b.id}>#{b.id} · {b.name}</option>)}</select>}
      </div>

      <ErrorNote error={error} />
      {!r ? <Skeleton className="h-96 rounded-2xl" /> : r.total_images === 0 ? <div className="panel"><EmptyState icon={FileBarChart} title="No images in this scope" /></div> : (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-5">
            {[['Images', r.total_images], ['Valid', r.validation.valid], ['Warnings', r.validation.warning], ['Rejected', r.validation.rejected],
              ['Defect rate', r.detection ? pct(r.detection.defect_rate) : 'not inspected']].map(([k, v]) => (
              <div key={k} className="panel px-4 py-3"><div className="text-[11px] uppercase tracking-wider text-slate-500">{k}</div><div className="text-2xl font-semibold tabular-nums text-slate-50">{v}</div></div>
            ))}
          </div>

          <div className="panel-pad">
            <h2 className="text-sm font-semibold">Recommendations</h2>
            <ul className="mt-3 space-y-2">
              {r.recommendations.map((x, i) => {
                const [Icon, cls, ic] = REC[x.level]
                return <li key={i} className={`flex items-start gap-3 rounded-xl border px-4 py-3 text-sm ${cls}`}><Icon size={16} className={`mt-0.5 shrink-0 ${ic}`} />{x.text}</li>
              })}
            </ul>
          </div>

          <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
            {Object.entries(r.metrics).map(([k, m]) => (
              <div key={k} className="panel-pad">
                <div className="flex items-baseline justify-between"><h3 className="text-sm font-semibold">{m.label}</h3><span className="font-mono text-xs text-slate-400">median {m.stats.median}</span></div>
                <div className="mt-3 h-24 -mx-1">
                  <ResponsiveContainer>
                    <BarChart data={m.histogram} barCategoryGap={1}>
                      <XAxis dataKey="x0" hide />
                      <Tooltip {...c.tooltip} labelFormatter={(_, p) => p?.[0] ? `${p[0].payload.x0} – ${p[0].payload.x1}` : ''} />
                      <Bar dataKey="count" name="Images" fill={c.signal} fillOpacity={0.75} radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="mt-2 grid grid-cols-3 gap-1 text-center text-[10px]">
                  {[['p5', m.stats.p5], ['mean', m.stats.mean], ['p95', m.stats.p95]].map(([a, b]) => (
                    <div key={a} className="rounded bg-ink-800 py-1"><div className="text-slate-500">{a}</div><div className="font-mono text-slate-200">{b}</div></div>
                  ))}
                </div>
              </div>
            ))}
          </div>

          {r.categories.length > 1 && (
            <div className="panel-pad overflow-x-auto">
              <h2 className="mb-3 text-sm font-semibold">By product category</h2>
              <table className="table-base min-w-[640px]">
                <thead><tr><th>Category</th><th className="text-right">Images</th><th className="text-right">Sharpness</th><th className="text-right">Brightness</th><th className="text-right">Contrast</th><th className="text-right">Noise σ</th><th className="text-right">Entropy</th></tr></thead>
                <tbody>{r.categories.map((c) => (
                  <tr key={c.category}><td className="font-mono text-slate-200">{c.category}</td>{['images', 'sharpness', 'brightness', 'contrast', 'noise_sigma', 'entropy'].map((k) => <td key={k} className="text-right font-mono text-slate-400">{c[k]}</td>)}</tr>
                ))}</tbody>
              </table>
            </div>
          )}

          <div className="panel-pad overflow-x-auto">
            <h2 className="text-sm font-semibold">Statistical outliers</h2>
            <p className="mb-3 text-xs text-slate-500">Robust z-score (based on the median) above 3.5 on any metric. Check these images before trusting their detection results.</p>
            {r.outliers.length === 0 ? <div className="text-sm text-slate-500">No outliers found.</div> : (
              <table className="table-base min-w-[560px]">
                <thead><tr><th>Image</th><th>Metric</th><th className="text-right">Value</th><th className="text-right">z</th></tr></thead>
                <tbody>{r.outliers.slice(0, 15).map((o, i) => (
                  <tr key={i}>
                    <td><Link className="text-signal hover:underline" to={`/app/batches/${o.batch_id}?image=${o.image_id}`}>{o.filename}</Link> <span className="text-xs text-slate-500">#{o.batch_id}</span></td>
                    <td className="text-slate-300">{r.metrics[o.metric]?.label || o.metric} <span className={`text-xs ${o.direction === 'high' ? 'text-amber-300' : 'text-sky-300'}`}>({o.direction})</span></td>
                    <td className="text-right font-mono text-slate-200">{o.value}</td>
                    <td className="text-right font-mono text-slate-400">{o.z}</td>
                  </tr>
                ))}</tbody>
              </table>
            )}
          </div>
          <div className="text-xs text-slate-500">Generated {new Date(r.generated_at).toLocaleString()} · {r.analysed_images} of {r.total_images} images analysed</div>
        </div>
      )}
    </>
  )
}
