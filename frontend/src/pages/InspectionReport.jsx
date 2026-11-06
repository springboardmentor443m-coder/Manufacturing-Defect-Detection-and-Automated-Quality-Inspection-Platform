import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { ArrowLeft, Printer } from 'lucide-react'
import { api } from '../api'
import Logo from '../components/Logo.jsx'
import { DISPOSITION, DecisionBadge, ErrorNote, SeverityBadge, Skeleton, fmtDate, fmtType, pct } from '../components/ui.jsx'

export default function InspectionReport() {
  const { id } = useParams()
  const [r, setR] = useState(null)
  const [error, setError] = useState('')
  useEffect(() => { api.batchReport(id).then(setR).catch((e) => setError(e.message)) }, [id])
  if (error) return <ErrorNote error={error} />
  if (!r) return <Skeleton className="h-[80vh] rounded-2xl" />
  const b = r.batch
  const d = r.disposition

  return (
    <div className="mx-auto max-w-5xl">
      <div className="mb-4 flex items-center justify-between print:hidden">
        <Link to={`/app/batches/${id}`} className="inline-flex items-center gap-1.5 text-sm text-slate-400 hover:text-slate-100"><ArrowLeft size={15} />Back to batch</Link>
        <button className="btn-primary" onClick={() => window.print()}><Printer size={15} />Print / save PDF</button>
      </div>

      <article className="panel p-8 print:border-0 print:shadow-none">
        <header className="flex flex-wrap items-start justify-between gap-4 border-b border-ink-700 pb-6">
          <div>
            <Logo />
            <h1 className="mt-4 text-2xl font-semibold">Inspection report: lot #{b.id}</h1>
            <p className="mt-1 text-sm text-slate-400">{b.name} · <span className="font-mono">{b.product_category}</span> · {b.source} · created {fmtDate(b.created_at)} by {b.created_by_name}</p>
          </div>
          <div className="text-right text-xs text-slate-500">
            <div>Report generated {fmtDate(r.generated_at)}</div><div>by {r.generated_by}</div>
            <div className="mt-1 font-mono">patchcore-r18-v1 · softmax-topk-r18-v1</div>
          </div>
        </header>

        <section className={`mt-6 rounded-2xl border px-5 py-4 ${DISPOSITION[d.status]}`}>
          <div className="text-[11px] uppercase tracking-[.2em] opacity-70">Lot disposition</div>
          <div className="mt-1 text-xl font-semibold">{d.label}</div>
          {d.assessed > 0 && <div className="mt-1 text-sm opacity-80">Yield {pct(d.yield)} · failure rate {pct(d.fail_rate)} (AQL {pct(d.aql, 0)}) · {d.critical} critical</div>}
        </section>

        <section className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {[['Parts', b.image_count], ['Inspected', b.inspected_count], ['Defective', b.defect_count], ['Rejected at intake', b.rejected_count]].map(([k, v]) => (
            <div key={k} className="rounded-xl border border-ink-700 px-4 py-3"><div className="text-[11px] uppercase tracking-wider text-slate-500">{k}</div><div className="text-2xl font-semibold text-slate-50">{v}</div></div>
          ))}
        </section>

        <section className="mt-6 grid gap-6 md:grid-cols-3">
          <div>
            <h2 className="text-sm font-semibold">Decisions</h2>
            <ul className="mt-2 space-y-1 text-sm">{Object.entries(r.decisions).map(([k, v]) => <li key={k} className="flex justify-between"><span className="font-mono uppercase text-slate-400">{k}</span><span className="text-slate-100">{v}</span></li>)}</ul>
          </div>
          <div>
            <h2 className="text-sm font-semibold">Severity</h2>
            <ul className="mt-2 space-y-1 text-sm">{Object.entries(r.severity_levels).map(([k, v]) => <li key={k} className="flex justify-between"><SeverityBadge level={k} /><span className="text-slate-100">{v}</span></li>)}</ul>
          </div>
          <div>
            <h2 className="text-sm font-semibold">Defect types</h2>
            <ul className="mt-2 space-y-1 text-sm">{r.defect_types.length ? r.defect_types.map((t) => <li key={t.type} className="flex justify-between"><span className="text-slate-300">{fmtType(t.type)}</span><span className="text-slate-100">{t.count}</span></li>) : <li className="text-slate-500">none</li>}</ul>
          </div>
        </section>

        {r.ground_truth_check && (
          <section className="mt-6 rounded-xl bg-ink-850 px-4 py-3 text-sm text-slate-300">
            Ground-truth check ({r.ground_truth_check.n} labelled parts): detection agrees on <b className="text-slate-100">{pct(r.ground_truth_check.detection_agreement)}</b>
            {r.ground_truth_check.type_agreement != null && <>, defect type agrees on <b className="text-slate-100">{pct(r.ground_truth_check.type_agreement)}</b> of {r.ground_truth_check.type_n} classified defects</>}.
          </section>
        )}

        <section className="mt-6">
          <h2 className="text-sm font-semibold">Recommendations</h2>
          <ol className="mt-2 list-decimal space-y-1 pl-5 text-sm text-slate-300">{r.recommendations.map((x, i) => <li key={i}>{x}</li>)}</ol>
        </section>

        <section className="mt-6 overflow-x-auto">
          <h2 className="mb-2 text-sm font-semibold">Part-by-part results</h2>
          <table className="table-base min-w-[760px] text-xs">
            <thead><tr><th>#</th><th>Part</th><th>Truth</th><th className="text-right">Anomaly</th><th>Defect type</th><th>Severity</th><th>Decision</th><th>Action</th></tr></thead>
            <tbody>{r.parts.map((p, i) => (
              <tr key={p.image_id}>
                <td className="text-slate-500">{i + 1}</td>
                <td className="font-mono text-slate-300">{p.filename}</td>
                <td className="text-slate-400">{p.ground_truth ? fmtType(p.ground_truth) : '—'}</td>
                <td className="text-right font-mono text-slate-300">{p.anomaly_score != null ? Math.round(p.anomaly_score) : '—'}</td>
                <td className="text-slate-300">{p.defect_type ? `${fmtType(p.defect_type)} (${Math.round(p.type_probability * 100)}%)` : '—'}</td>
                <td>{p.severity_level ? <SeverityBadge level={p.severity_level} score={p.severity_score} /> : '—'}</td>
                <td>{p.decision ? <DecisionBadge assessment={p} /> : <span className="text-slate-500">{p.validation === 'rejected' ? 'rejected at intake' : 'not inspected'}</span>}</td>
                <td className="max-w-[220px] text-slate-500">{p.action || ''}</td>
              </tr>
            ))}</tbody>
          </table>
        </section>

        <footer className="mt-10 grid gap-8 border-t border-ink-700 pt-6 text-xs text-slate-500 sm:grid-cols-2">
          <div><div className="h-10 border-b border-ink-600" /><div className="mt-1">Quality engineer, signature & date</div></div>
          <div><div className="h-10 border-b border-ink-600" /><div className="mt-1">Factory supervisor, signature & date</div></div>
        </footer>
      </article>
    </div>
  )
}
