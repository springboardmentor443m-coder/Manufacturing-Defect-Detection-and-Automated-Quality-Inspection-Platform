import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ComposedChart, Line, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { AlertOctagon, BrainCircuit, Gauge, RefreshCw, ScanSearch, ShieldCheck, Timer } from 'lucide-react'
import { api } from '../api'
import { AuthImage, EmptyState, ErrorNote, LabelBadge, PageHeader, Skeleton, StatCard, pct, timeAgo } from '../components/ui.jsx'
import { chartTooltip } from './Dashboard.jsx'

const axis = { stroke: '#3A4658', fontSize: 11, tickLine: false, axisLine: false }

export default function Monitor() {
  const [s, setS] = useState(null)
  const [error, setError] = useState('')
  const [live, setLive] = useState(true)

  const load = () => api.detectionStats().then(setS).catch((e) => setError(e.message))
  useEffect(() => { load() }, [])
  useEffect(() => {
    if (!live) return
    const t = setInterval(load, 5000)
    return () => clearInterval(t)
  }, [live])

  return (
    <>
      <PageHeader eyebrow="Monitor" title="Inspection monitor"
        desc="Live results from the defect detection models: pass/fail rates, how well they agree with known labels, how fast they run, and the latest defects found."
        actions={<>
          <button onClick={() => setLive((l) => !l)} className={`btn-ghost ${live ? 'border-pass/40 text-pass' : ''}`}>
            <span className={`h-2 w-2 rounded-full ${live ? 'bg-pass animate-pulse' : 'bg-slate-600'}`} />{live ? 'Live' : 'Paused'}
          </button>
          <button onClick={load} className="btn-ghost"><RefreshCw size={15} />Refresh</button>
        </>} />
      <ErrorNote error={error} />
      {!s ? <Skeleton className="h-96 rounded-2xl" /> : s.inspected === 0 ? (
        <div className="panel"><EmptyState icon={ScanSearch} title="No inspections yet"
          desc="Train a model on the Detection Models page, then run inspection on a batch or capture from the line camera."
          action={<Link to="/app/models" className="btn-primary"><BrainCircuit size={15} />Go to models</Link>} /></div>
      ) : <Content s={s} />}
    </>
  )
}

function Content({ s }) {
  const days = s.per_day.map((d) => ({ ...d, day: new Date(d.date).toLocaleDateString(undefined, { month: 'short', day: 'numeric' }), rate: d.inspected ? +(d.defective / d.inspected * 100).toFixed(1) : null }))
  const gt = s.ground_truth
  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="Images inspected" value={s.inspected} icon={ScanSearch} spark={s.per_day.map((d) => d.inspected)} />
        <StatCard label="Defects found" value={s.defective} icon={AlertOctagon} tone="fail" delay={60} hint={`${pct(s.defect_rate)} defect rate · ${s.regions_found} regions localised`} />
        <StatCard label="Pass rate" value={Math.round(s.pass_rate * 100)} icon={ShieldCheck} tone="pass" delay={120} hint="% of inspected parts passed" />
        <StatCard label="Mean latency (ms)" value={Math.round(s.latency_ms.mean)} icon={Timer} tone="warn" delay={180} hint={`p95 ${s.latency_ms.p95} ms per image on CPU`} />
      </div>

      <div className="grid gap-4 xl:grid-cols-3">
        <div className="panel-pad xl:col-span-2">
          <Title t="Throughput & defect rate" sub="Inspections per day (bars) and defect rate in % (line)" />
          <div className="h-64 -ml-3">
            <ResponsiveContainer>
              <ComposedChart data={days}>
                <CartesianGrid stroke="#1B2430" vertical={false} />
                <XAxis dataKey="day" {...axis} interval="preserveStartEnd" />
                <YAxis yAxisId="l" allowDecimals={false} {...axis} width={36} />
                <YAxis yAxisId="r" orientation="right" domain={[0, 100]} {...axis} width={36} unit="%" />
                <Tooltip {...chartTooltip} />
                <Bar yAxisId="l" dataKey="inspected" name="Inspected" fill="#22D3EE" fillOpacity={0.35} radius={[4, 4, 0, 0]} />
                <Line yAxisId="r" dataKey="rate" name="Defect rate %" stroke="#F43F5E" strokeWidth={2} dot={{ r: 2.5, fill: '#F43F5E' }} connectNulls />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="panel-pad">
          <Title t="Model vs ground truth" sub={gt ? `${gt.n} images with known labels` : 'No labelled images inspected'} />
          {gt ? (<>
            <div className="grid grid-cols-[auto_1fr_1fr] gap-1.5 text-center text-xs">
              <div /><div className="text-slate-500">pred. pass</div><div className="text-slate-500">pred. defect</div>
              <div className="self-center pr-2 text-right text-slate-500">good</div>
              <div className="rounded-lg bg-pass/15 py-4 text-xl font-semibold text-pass">{gt.tn}</div>
              <div className="rounded-lg bg-warn/10 py-4 text-xl font-semibold text-warn">{gt.fp}</div>
              <div className="self-center pr-2 text-right text-slate-500">defect</div>
              <div className="rounded-lg bg-fail/15 py-4 text-xl font-semibold text-fail">{gt.fn}</div>
              <div className="rounded-lg bg-pass/15 py-4 text-xl font-semibold text-pass">{gt.tp}</div>
            </div>
            <div className="mt-4 grid grid-cols-4 gap-2 text-center">
              {[['Acc', gt.accuracy], ['Prec', gt.precision], ['Recall', gt.recall], ['F1', gt.f1]].map(([k, v]) => (
                <div key={k} className="rounded-lg bg-ink-800 py-2"><div className="text-sm font-semibold text-slate-100">{pct(v, 0)}</div><div className="text-[10px] uppercase text-slate-500">{k}</div></div>
              ))}
            </div>
          </>) : <EmptyState icon={Gauge} title="Nothing to compare" />}
        </div>
      </div>

      <div className="grid gap-4 xl:grid-cols-2">
        <div className="panel-pad">
          <Title t="Anomaly score distribution" sub="Normalised 0–100. At 50 or above, a part is flagged as defective." />
          <div className="h-52 -ml-3">
            <ResponsiveContainer>
              <BarChart data={s.score_histogram.map((h) => ({ ...h, label: h.x0 }))} barCategoryGap={1}>
                <CartesianGrid stroke="#1B2430" vertical={false} />
                <XAxis dataKey="label" {...axis} />
                <YAxis allowDecimals={false} {...axis} width={30} />
                <Tooltip {...chartTooltip} labelFormatter={(l) => `score ${l}–${l + 5}`} />
                <ReferenceLine x={50} stroke="#F8FAFC" strokeDasharray="4 3" />
                <Bar dataKey="count" name="Images" radius={[3, 3, 0, 0]} fill="#22D3EE"
                  shape={(p) => <rect x={p.x} y={p.y} width={p.width} height={p.height} rx={3} fill={p.payload.x0 >= 50 ? '#F43F5E' : '#22D3EE'} />} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="panel-pad">
          <Title t="Defect rate by product" sub="Share of inspected parts flagged" />
          <ul className="space-y-3">
            {s.per_category.map((c) => (
              <li key={c.category}>
                <div className="flex justify-between text-xs"><span className="font-mono text-slate-300">{c.category}</span><span className="text-slate-500">{c.defective}/{c.inspected} · <span className="text-slate-200">{pct(c.defect_rate, 0)}</span></span></div>
                <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-ink-700"><div className="h-full rounded-full bg-gradient-to-r from-amber-400 to-fail" style={{ width: `${c.defect_rate * 100}%` }} /></div>
              </li>
            ))}
          </ul>
        </div>
      </div>

      <div className="panel-pad">
        <Title t="Latest defects" sub="Most recent parts the models flagged" />
        {s.recent_defects.length === 0 ? <EmptyState icon={ShieldCheck} title="No defects detected" /> : (
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 xl:grid-cols-6">
            {s.recent_defects.map((d) => (
              <Link key={d.image_id} to={`/app/batches/${d.batch_id}?image=${d.image_id}`} className="group overflow-hidden rounded-xl border border-ink-700 bg-ink-850 hover:border-fail/50 transition">
                <div className="relative aspect-square">
                  <AuthImage path={`/images/${d.image_id}/thumb`} className="h-full w-full object-cover" />
                  <AuthImage path={`/images/${d.image_id}/heatmap`} className="pointer-events-none absolute inset-0 h-full w-full object-cover opacity-80" />
                  <span className="absolute right-1.5 top-1.5 rounded-md bg-fail px-1.5 py-0.5 font-mono text-[10px] font-semibold text-white">{Math.round(d.score)}</span>
                </div>
                <div className="p-2">
                  <div className="truncate font-mono text-[11px] text-slate-300">{d.category}</div>
                  <div className="mt-1 flex items-center justify-between gap-1"><LabelBadge label={d.ground_truth} /><span className="text-[10px] text-slate-500">{timeAgo(d.at)}</span></div>
                </div>
              </Link>
            ))}
          </div>
        )}
      </div>
    </div>
  )
}

const Title = ({ t, sub }) => <div className="mb-4"><h2 className="text-sm font-semibold text-slate-100">{t}</h2>{sub && <p className="mt-0.5 text-xs text-slate-500">{sub}</p>}</div>
