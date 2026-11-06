import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { AlertTriangle, CheckCircle2, Download, Factory, Info, Printer, XCircle } from 'lucide-react'
import { api } from '../api'
import { useToast } from '../components/Toast.jsx'
import { EmptyState, ErrorNote, PageHeader, Skeleton, fmtType, pct } from '../components/ui.jsx'

const INS = { critical: [XCircle, 'border-fail/30 bg-fail/10', 'text-fail'], warning: [AlertTriangle, 'border-warn/30 bg-warn/10', 'text-warn'],
  info: [Info, 'border-signal/25 bg-signal/5', 'text-signal'], ok: [CheckCircle2, 'border-pass/30 bg-pass/10', 'text-pass'] }

export default function ProductionReport() {
  const toast = useToast()
  const [days, setDays] = useState(30)
  const [r, setR] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => { setR(null); api.productionReport({ days }).then(setR).catch((e) => setError(e.message)) }, [days])

  const csv = async () => {
    try {
      const blob = await api.productionCsv({ days })
      const a = Object.assign(document.createElement('a'), { href: URL.createObjectURL(blob), download: `production_report_${days}d.csv` })
      a.click(); URL.revokeObjectURL(a.href)
    } catch (e) { toast('Export failed', { type: 'error', desc: e.message }) }
  }

  return (
    <>
      <PageHeader eyebrow="Monitor" title="Production quality report"
        desc="Yield, failures, critical defects and review backlog for each product line, with operational insights and process-control alerts."
        actions={<>
          <select className="input w-auto print:hidden" value={days} onChange={(e) => setDays(+e.target.value)}>{[7, 14, 30, 90].map((d) => <option key={d} value={d}>Last {d} days</option>)}</select>
          <button className="btn-ghost print:hidden" onClick={() => window.print()}><Printer size={15} />Print</button>
          <button className="btn-primary print:hidden" onClick={csv} disabled={!r}><Download size={15} />CSV</button>
        </>} />
      <ErrorNote error={error} />
      {!r ? <Skeleton className="h-96 rounded-2xl" /> : r.summary.inspected === 0 ? <div className="panel"><EmptyState icon={Factory} title="No assessed production in this period" /></div> : (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3 md:grid-cols-3 xl:grid-cols-6">
            {[['Parts inspected', r.summary.inspected], ['Batches', r.summary.batches], ['Yield', pct(r.summary.yield)], ['Failed', r.summary.failed],
              ['Critical', r.summary.critical], ['Pending review', r.summary.pending_review]].map(([k, v]) => (
              <div key={k} className="panel px-4 py-3"><div className="text-[11px] uppercase tracking-wider text-slate-500">{k}</div><div className="text-2xl font-semibold tabular-nums text-slate-50">{v}</div></div>
            ))}
          </div>

          <div className="panel-pad">
            <h2 className="text-sm font-semibold">Operational insights</h2>
            <ul className="mt-3 space-y-2">{r.insights.map((x, i) => {
              const [Icon, cls, ic] = INS[x.level]
              return <li key={i} className={`flex items-start gap-3 rounded-xl border px-4 py-3 text-sm text-slate-200 ${cls}`}><Icon size={16} className={`mt-0.5 shrink-0 ${ic}`} />{x.text}</li>
            })}</ul>
          </div>

          <div className="panel-pad overflow-x-auto">
            <h2 className="mb-3 text-sm font-semibold">By product line</h2>
            <table className="table-base min-w-[860px]">
              <thead><tr><th>Product</th><th className="text-right">Batches</th><th className="text-right">Inspected</th><th>Yield</th><th className="text-right">Failed</th><th className="text-right">Critical</th><th className="text-right">High</th><th>Top defect</th><th className="text-right">Mean severity</th><th className="text-right">Review</th></tr></thead>
              <tbody>{r.categories.map((c) => (
                <tr key={c.category}>
                  <td className="font-mono text-slate-100">{c.category}</td>
                  <td className="text-right text-slate-400">{c.batches}</td>
                  <td className="text-right text-slate-300">{c.inspected}</td>
                  <td><div className="flex items-center gap-2"><div className="h-1.5 w-20 overflow-hidden rounded-full bg-ink-700"><div className={`h-full ${c.yield >= 0.9 ? 'bg-pass' : c.yield >= 0.7 ? 'bg-warn' : 'bg-fail'}`} style={{ width: `${c.yield * 100}%` }} /></div><span className="font-mono text-xs text-slate-300">{pct(c.yield, 0)}</span></div></td>
                  <td className="text-right text-slate-300">{c.failed}</td>
                  <td className={`text-right ${c.critical ? 'text-fail' : 'text-slate-500'}`}>{c.critical}</td>
                  <td className={`text-right ${c.high ? 'text-orange-300' : 'text-slate-500'}`}>{c.high}</td>
                  <td className="text-slate-300">{c.top_defect ? <>{fmtType(c.top_defect)} <span className="text-xs text-slate-500">×{c.top_defect_count}</span></> : '—'}</td>
                  <td className="text-right font-mono text-slate-300">{c.mean_severity ?? '—'}</td>
                  <td className={`text-right ${c.pending_review ? 'text-sky-300' : 'text-slate-500'}`}>{c.pending_review}</td>
                </tr>
              ))}</tbody>
            </table>
          </div>

          {r.alerts.length > 0 && (
            <div className="panel-pad">
              <h2 className="mb-3 text-sm font-semibold">Process-control alerts</h2>
              <ul className="space-y-1.5 text-xs">{r.alerts.map((a, i) => (
                <li key={i} className="flex flex-wrap gap-2 rounded-lg bg-ink-850 px-3 py-2">
                  <span className={a.level === 'critical' ? 'text-fail' : 'text-warn'}>●</span><span className="font-mono text-slate-300">{a.category}</span>
                  <span className="flex-1 text-slate-300">{a.message}</span><Link className="text-signal" to={`/app/batches/${a.batch_id}`}>#{a.batch_id}</Link>
                </li>
              ))}</ul>
            </div>
          )}
          <div className="text-xs text-slate-500">Generated {new Date(r.generated_at).toLocaleString()} · period: last {r.period_days} days</div>
        </div>
      )}
    </>
  )
}
