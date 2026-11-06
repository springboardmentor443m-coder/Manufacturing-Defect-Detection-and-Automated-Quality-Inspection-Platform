import { useEffect, useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Bar, BarChart, CartesianGrid, Cell, ComposedChart, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, ZAxis,
} from 'recharts'
import { AlertTriangle, ChartPie, ClipboardCheck, RefreshCw, ShieldAlert, Siren, Target } from 'lucide-react'
import { api } from '../api'
import { EmptyState, ErrorNote, PageHeader, SEVERITY, Skeleton, StatCard, fmtType, pct } from '../components/ui.jsx'
import { chartTooltip } from './Dashboard.jsx'

const axis = { stroke: '#3A4658', fontSize: 11, tickLine: false, axisLine: false }
const LEVELS = ['critical', 'high', 'medium', 'low']

export default function Analytics() {
  const [category, setCategory] = useState('')
  const [days, setDays] = useState(30)
  const [a, setA] = useState(null)
  const [spc, setSpc] = useState(null)
  const [error, setError] = useState('')
  const [cats, setCats] = useState([])

  const load = () => {
    const p = { days, ...(category ? { category } : {}) }
    setA(null)
    Promise.all([api.defectAnalytics(p), api.spc(category ? { category } : {})])
      .then(([x, s]) => { setA(x); setSpc(s); if (!category) setCats(Object.keys(s.charts).sort()) })
      .catch((e) => setError(e.message))
  }
  useEffect(load, [category, days]) // eslint-disable-line react-hooks/exhaustive-deps

  return (
    <>
      <PageHeader eyebrow="Monitor" title="Defect analytics"
        desc="What's going wrong, how serious it is, and whether each process is stable. Includes defect-type Pareto, severity mix and control charts with automatic trend alerts."
        actions={<>
          <select className="input w-auto font-mono" value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="">All products</option>{cats.map((c) => <option key={c}>{c}</option>)}
          </select>
          <select className="input w-auto" value={days} onChange={(e) => setDays(+e.target.value)}>
            {[7, 14, 30, 90].map((d) => <option key={d} value={d}>Last {d} days</option>)}
          </select>
          <button className="btn-ghost" onClick={load} aria-label="Refresh"><RefreshCw size={15} /></button>
        </>} />
      <ErrorNote error={error} />
      {!a ? <Skeleton className="h-96 rounded-2xl" /> : a.assessed === 0 ? (
        <div className="panel"><EmptyState icon={ChartPie} title="No assessed inspections yet" desc="Run inspection on a batch. Each part gets a defect type, severity and decision, and the analytics appear here." /></div>
      ) : <Content a={a} spc={spc} category={category} />}
    </>
  )
}

function Content({ a, spc, category }) {
  const [chartCat, setChartCat] = useState(category || Object.keys(spc.charts)[0])
  useEffect(() => { setChartCat(category || Object.keys(spc.charts)[0]) }, [category, spc])
  const chart = spc.charts[chartCat]
  const sevData = LEVELS.map((l) => ({ level: l, count: a.severity_levels[l] || 0 }))
  const matrixCats = Object.keys(a.matrix).sort()
  const matrixTypes = useMemo(() => [...new Set(Object.values(a.matrix).flatMap(Object.keys))].sort(), [a])
  const matrixMax = Math.max(1, ...Object.values(a.matrix).flatMap(Object.values))

  return (
    <div className="space-y-5">
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <StatCard label="First-pass yield %" value={Math.round(a.yield * 100)} icon={Target} tone="pass" hint={`${a.assessed} parts assessed`} />
        <StatCard label="Defective parts" value={a.defective} icon={ShieldAlert} tone="fail" delay={60} hint={`${pct(a.defective / a.assessed)} defect rate`} />
        <StatCard label="Critical defects" value={a.severity_levels.critical} icon={Siren} tone="fail" delay={120} hint="Rejected and sent to the inspection workflow" />
        <StatCard label="Awaiting review" value={a.review_pending} icon={ClipboardCheck} tone="warn" delay={180} hint="Confidence below 70" />
      </div>

      {spc.alerts.length > 0 && (
        <div className="panel-pad border-warn/30">
          <h2 className="flex items-center gap-2 text-sm font-semibold"><AlertTriangle size={15} className="text-warn" />Trend alerts <span className="chip bg-warn/15 text-warn ring-warn/30">{spc.alerts.length}</span></h2>
          <ul className="mt-3 max-h-48 space-y-1.5 overflow-y-auto pr-1">
            {spc.alerts.slice(0, 12).map((al, i) => (
              <li key={i} className={`flex flex-wrap items-center gap-2 rounded-lg px-3 py-2 text-xs ${al.level === 'critical' ? 'bg-fail/10 text-rose-100' : 'bg-warn/10 text-amber-100'}`}>
                <span className={`chip ${al.level === 'critical' ? 'bg-fail/20 text-fail ring-fail/30' : 'bg-warn/20 text-warn ring-warn/30'}`}>{al.level}</span>
                <span className="font-mono text-slate-300">{al.category}</span>
                <span className="flex-1">{al.message}</span>
                <Link to={`/app/batches/${al.batch_id}`} className="text-signal hover:underline">#{al.batch_id}</Link>
              </li>
            ))}
          </ul>
        </div>
      )}

      <div className="grid gap-4 xl:grid-cols-3">
        <div className="panel-pad xl:col-span-2">
          <Title t="Defect Pareto" sub="Defect types by frequency, with the cumulative share (line). Fixing the left-most bars removes most defects." />
          {a.pareto.length === 0 ? <EmptyState icon={ChartPie} title="No defects found" /> : (
            <div className="h-72 -ml-3">
              <ResponsiveContainer>
                <ComposedChart data={a.pareto.slice(0, 15).map((p) => ({ ...p, label: fmtType(p.type), cum: +(p.cumulative * 100).toFixed(1) }))} margin={{ bottom: 40 }}>
                  <CartesianGrid stroke="#1B2430" vertical={false} />
                  <XAxis dataKey="label" {...axis} angle={-35} textAnchor="end" interval={0} height={60} />
                  <YAxis yAxisId="l" allowDecimals={false} {...axis} width={32} />
                  <YAxis yAxisId="r" orientation="right" domain={[0, 100]} unit="%" {...axis} width={40} />
                  <Tooltip {...chartTooltip} />
                  <ReferenceLine yAxisId="r" y={80} stroke="#FBBF24" strokeDasharray="4 3" label={{ value: '80%', fill: '#FBBF24', fontSize: 10, position: 'right' }} />
                  <Bar yAxisId="l" dataKey="count" name="Defects" fill="#E879F9" radius={[4, 4, 0, 0]} />
                  <Line yAxisId="r" dataKey="cum" name="Cumulative %" stroke="#22D3EE" strokeWidth={2} dot={{ r: 2.5 }} />
                </ComposedChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
        <div className="panel-pad">
          <Title t="Severity distribution" sub="Defective parts by level (size 30 · location 25 · type 25 · confidence 20)" />
          <div className="h-44 -ml-3">
            <ResponsiveContainer>
              <BarChart data={sevData} layout="vertical">
                <XAxis type="number" allowDecimals={false} {...axis} />
                <YAxis type="category" dataKey="level" {...axis} stroke="#94A3B8" width={64} tickFormatter={(l) => SEVERITY[l].label} />
                <Tooltip {...chartTooltip} />
                <Bar dataKey="count" name="Parts" radius={[0, 5, 5, 0]} barSize={18}>{sevData.map((d) => <Cell key={d.level} fill={SEVERITY[d.level].color} />)}</Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
          {a.mean_scores.severity != null && (
            <div className="mt-3 grid grid-cols-5 gap-1 text-center text-[10px]">
              {[['Size', 'size'], ['Loc.', 'location'], ['Type', 'type'], ['Conf.', 'confidence'], ['Total', 'severity']].map(([l, k]) => (
                <div key={k} className={`rounded-lg py-1.5 ${k === 'severity' ? 'bg-signal/10' : 'bg-ink-800'}`}><div className="text-slate-500">{l}</div><div className="font-mono text-sm text-slate-100">{a.mean_scores[k]}</div></div>
              ))}
            </div>
          )}
          <div className="mt-2 text-[10px] text-slate-500">Mean sub-scores across defective parts</div>
        </div>
      </div>

      {chart && (
        <div className="panel-pad">
          <div className="flex flex-wrap items-start justify-between gap-3">
            <Title t="Statistical process control: p-chart" sub="Defect (nonconforming) rate per inspection batch, with 3σ control limits. Points outside the limits mean special-cause variation; red dots mark rule violations, including the Mann–Kendall drift test." />
            <div className="flex items-center gap-2">
              {!category && <select className="input w-auto py-1.5 font-mono text-xs" value={chartCat} onChange={(e) => setChartCat(e.target.value)}>{Object.keys(spc.charts).sort().map((c) => <option key={c}>{c}</option>)}</select>}
              <span className={`chip ${spc.status[chartCat] === 'in_control' ? 'bg-pass/10 text-pass ring-pass/25' : spc.status[chartCat] === 'warning' ? 'bg-warn/15 text-warn ring-warn/30' : 'bg-fail/15 text-fail ring-fail/30'}`}>{spc.status[chartCat]?.replaceAll('_', ' ')}</span>
            </div>
          </div>
          <div className="h-64 -ml-3">
            <ResponsiveContainer>
              <LineChart data={chart.points.map((p, i) => ({ ...p, idx: `#${p.batch_id}`, pp: +(p.p * 100).toFixed(1), u: +(p.ucl * 100).toFixed(1), l: +(p.lcl * 100).toFixed(1), c: +(p.center * 100).toFixed(1) }))}>
                <CartesianGrid stroke="#1B2430" vertical={false} />
                <XAxis dataKey="idx" {...axis} />
                <YAxis unit="%" domain={[0, 100]} {...axis} width={44} />
                <Tooltip {...chartTooltip} formatter={(v, n) => [`${v}%`, n]} labelFormatter={(l, p) => p?.[0] ? `${l} · ${p[0].payload.name} (n=${p[0].payload.n})` : l} />
                <Line dataKey="u" name="UCL" stroke="#F43F5E" strokeDasharray="5 4" dot={false} strokeWidth={1.2} type="stepAfter" />
                <Line dataKey="c" name="Centre" stroke="#64748B" dot={false} strokeWidth={1} />
                <Line dataKey="l" name="LCL" stroke="#F43F5E" strokeDasharray="5 4" dot={false} strokeWidth={1.2} type="stepAfter" />
                <Line dataKey="pp" name="Defect rate" stroke="#22D3EE" strokeWidth={2}
                  dot={(p) => <circle key={p.index} cx={p.cx} cy={p.cy} r={p.payload.signals.length ? 5 : 3} fill={p.payload.signals.length ? '#F43F5E' : '#22D3EE'} stroke="#0B0F15" strokeWidth={1.5} />} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}

      <div className="grid gap-4 xl:grid-cols-2">
        <div className="panel-pad">
          <Title t="Daily trend" sub="Defect rate (%) and mean severity of defective parts" />
          <div className="h-56 -ml-3">
            <ResponsiveContainer>
              <ComposedChart data={a.trend.map((t) => ({ ...t, day: t.date.slice(5), dr: +(t.defect_rate * 100).toFixed(1) }))}>
                <CartesianGrid stroke="#1B2430" vertical={false} />
                <XAxis dataKey="day" {...axis} />
                <YAxis yAxisId="l" unit="%" {...axis} width={40} domain={[0, 100]} />
                <YAxis yAxisId="r" orientation="right" {...axis} width={32} domain={[0, 100]} />
                <Tooltip {...chartTooltip} />
                <Bar yAxisId="l" dataKey="dr" name="Defect rate %" fill="#22D3EE" fillOpacity={0.35} radius={[4, 4, 0, 0]} />
                <Line yAxisId="r" dataKey="mean_severity" name="Mean severity" stroke="#FB923C" strokeWidth={2} connectNulls dot={{ r: 2.5 }} />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="panel-pad">
          <Title t="Defect size vs severity" sub="Each dot is one defective part, coloured by severity level" />
          <div className="h-56 -ml-3">
            <ResponsiveContainer>
              <ScatterChart>
                <CartesianGrid stroke="#1B2430" />
                <XAxis type="number" dataKey="area" name="Size score" domain={[0, 100]} {...axis} />
                <YAxis type="number" dataKey="severity" name="Severity" domain={[0, 100]} {...axis} width={32} />
                <ZAxis range={[28, 28]} />
                <Tooltip {...chartTooltip} cursor={{ strokeDasharray: '3 3' }} formatter={(v, n) => [v, n]} />
                {LEVELS.map((lv) => <Scatter key={lv} name={SEVERITY[lv].label} data={a.scatter.filter((s) => s.level === lv)} fill={SEVERITY[lv].color} fillOpacity={0.75} />)}
                {[40, 60, 80].map((y) => <ReferenceLine key={y} y={y} stroke="#263142" strokeDasharray="3 3" />)}
              </ScatterChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {matrixCats.length > 0 && (
        <div className="panel-pad overflow-x-auto">
          <Title t="Defect type × product heatmap" sub="Where each defect type occurs" />
          <table className="text-[11px]">
            <thead><tr><th />{matrixTypes.map((t) => <th key={t} className="h-24 px-0.5 align-bottom font-normal text-slate-500"><div className="w-6 origin-bottom-left translate-x-3 -rotate-60 whitespace-nowrap">{fmtType(t)}</div></th>)}</tr></thead>
            <tbody>
              {matrixCats.map((c) => (
                <tr key={c}>
                  <td className="pr-3 text-right font-mono text-slate-300">{c}</td>
                  {matrixTypes.map((t) => {
                    const v = a.matrix[c][t] || 0
                    return <td key={t} className="p-0.5"><div title={`${c} · ${fmtType(t)}: ${v}`} className="grid h-6 w-6 place-items-center rounded text-[9px] text-white/90"
                      style={{ background: v ? `rgba(232,121,249,${0.15 + 0.85 * (v / matrixMax)})` : '#131A22' }}>{v || ''}</div></td>
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <div className="panel-pad">
        <Title t="Quality-control decisions" sub="Outcome for each assessed part (after manual review)" />
        <div className="flex h-8 overflow-hidden rounded-lg">
          {[['pass', '#34D399'], ['accept', '#6EE7B7'], ['review', '#38BDF8'], ['rework', '#FB923C'], ['reject', '#F43F5E']].map(([d, c]) => {
            const v = a.decisions[d]
            return v ? <div key={d} title={`${d}: ${v}`} className="grid place-items-center font-mono text-[10px] font-semibold text-ink-950" style={{ width: `${(v / a.assessed) * 100}%`, background: c }}>{v / a.assessed > 0.06 ? `${d.toUpperCase()} ${v}` : ''}</div> : null
          })}
        </div>
        <div className="mt-2 flex flex-wrap gap-4 text-xs text-slate-400">{Object.entries(a.decisions).map(([d, v]) => <span key={d}><span className="font-mono uppercase text-slate-300">{d}</span> {v}</span>)}</div>
      </div>
    </div>
  )
}

const Title = ({ t, sub }) => <div className="mb-4"><h2 className="text-sm font-semibold text-slate-100">{t}</h2>{sub && <p className="mt-0.5 text-xs text-slate-500">{sub}</p>}</div>
