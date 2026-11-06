import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Cell, Pie, PieChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { ErrorNote, StatCard, fmtDate } from '../components/ui.jsx'

const VALIDATION_COLORS = { valid: '#10b981', warning: '#f59e0b', rejected: '#f43f5e' }

export default function Dashboard() {
  const [stats, setStats] = useState(null)
  const [error, setError] = useState('')

  useEffect(() => { api.stats().then(setStats).catch((e) => setError(e.message)) }, [])

  if (error) return <ErrorNote error={error} />
  if (!stats) return <div className="text-slate-500">Loading dashboard…</div>

  const validation = Object.entries(stats.by_validation).map(([name, value]) => ({ name, value }))
  const categories = Object.entries(stats.by_category).map(([name, value]) => ({ name, value }))
  const groundTruth = Object.entries(stats.by_ground_truth).filter(([k]) => k !== 'unlabelled')
  const perDay = stats.uploads_per_day.map((d) => ({ ...d, day: d.date.slice(5) }))

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-semibold">Inspection Dashboard</h1>

      <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
        <StatCard label="Images captured" value={stats.total_images} />
        <StatCard label="Inspection batches" value={stats.total_batches} />
        <StatCard label="Awaiting inspection" value={stats.pending_inspection} hint="Defect model arrives in Milestone 2" />
        <StatCard label="Rejected at validation" value={stats.by_validation.rejected || 0} />
      </div>

      <div className="grid lg:grid-cols-3 gap-4">
        <div className="card lg:col-span-2">
          <h2 className="font-medium mb-3">Images captured — last 14 days</h2>
          <div className="h-64">
            <ResponsiveContainer>
              <BarChart data={perDay}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="day" fontSize={12} />
                <YAxis allowDecimals={false} fontSize={12} />
                <Tooltip />
                <Bar dataKey="count" name="Images" fill="#6366f1" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
        <div className="card">
          <h2 className="font-medium mb-3">Image validation</h2>
          {validation.length === 0 ? <p className="text-sm text-slate-500">No images yet.</p> : (
            <>
              <div className="h-48">
                <ResponsiveContainer>
                  <PieChart>
                    <Pie data={validation} dataKey="value" nameKey="name" innerRadius={45} outerRadius={75}>
                      {validation.map((v) => <Cell key={v.name} fill={VALIDATION_COLORS[v.name]} />)}
                    </Pie>
                    <Tooltip />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <ul className="text-sm space-y-1">
                {validation.map((v) => (
                  <li key={v.name} className="flex justify-between">
                    <span className="flex items-center gap-2"><span className="w-2.5 h-2.5 rounded-full" style={{ background: VALIDATION_COLORS[v.name] }} />{v.name}</span>
                    <span>{v.value}</span>
                  </li>
                ))}
              </ul>
            </>
          )}
        </div>
      </div>

      <div className="grid lg:grid-cols-2 gap-4">
        <div className="card">
          <h2 className="font-medium mb-3">Images by product category</h2>
          {categories.length === 0 ? <p className="text-sm text-slate-500">No images yet.</p> : (
            <div className="h-56">
              <ResponsiveContainer>
                <BarChart data={categories} layout="vertical" margin={{ left: 20 }}>
                  <XAxis type="number" allowDecimals={false} fontSize={12} />
                  <YAxis type="category" dataKey="name" fontSize={12} width={90} />
                  <Tooltip />
                  <Bar dataKey="value" name="Images" fill="#0ea5e9" radius={[0, 4, 4, 0]} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>
        <div className="card">
          <h2 className="font-medium mb-3">Dataset ground truth (MVTec AD labels)</h2>
          {groundTruth.length === 0 ? <p className="text-sm text-slate-500">Import dataset images to see labels.</p> : (
            <ul className="text-sm divide-y">
              {groundTruth.sort((a, b) => b[1] - a[1]).map(([k, v]) => (
                <li key={k} className="flex justify-between py-1.5"><span>{k}</span><span className="font-medium">{v}</span></li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <div className="card overflow-x-auto">
        <div className="flex justify-between mb-3">
          <h2 className="font-medium">Recent batches</h2>
          <Link to="/batches" className="text-sm text-indigo-600">View all</Link>
        </div>
        <BatchTable batches={stats.recent_batches} />
      </div>
    </div>
  )
}

export function BatchTable({ batches }) {
  if (!batches.length) return <p className="text-sm text-slate-500">No batches yet.</p>
  return (
    <table className="w-full text-sm">
      <thead className="text-left text-slate-500">
        <tr><th className="py-2">Batch</th><th>Category</th><th>Source</th><th>Images</th><th>Valid / Warn / Rej</th><th>Created</th></tr>
      </thead>
      <tbody className="divide-y">
        {batches.map((b) => (
          <tr key={b.id} className="hover:bg-slate-50">
            <td className="py-2"><Link className="text-indigo-600 hover:underline" to={`/batches/${b.id}`}>{b.name}</Link></td>
            <td>{b.product_category}</td>
            <td className="capitalize">{b.source}</td>
            <td>{b.image_count}</td>
            <td>
              <span className="text-emerald-600">{b.valid_count}</span> / <span className="text-amber-600">{b.warning_count}</span> / <span className="text-rose-600">{b.rejected_count}</span>
            </td>
            <td className="text-slate-500 whitespace-nowrap">{fmtDate(b.created_at)}<div className="text-xs">{b.created_by_name}</div></td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}
