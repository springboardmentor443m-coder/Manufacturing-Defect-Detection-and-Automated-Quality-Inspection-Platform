import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { ErrorNote } from '../components/ui.jsx'

export default function Dataset() {
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [category, setCategory] = useState('')
  const [split, setSplit] = useState('test')
  const [limit, setLimit] = useState(50)
  const [cam, setCam] = useState({ count: 10, defect_ratio: 0.3, station: 'Line-1 / Cam-A' })
  const [busy, setBusy] = useState('')
  const [created, setCreated] = useState(null)

  useEffect(() => {
    api.dataset().then((d) => { setData(d); if (d.categories[0]) setCategory(d.categories[0].name) })
      .catch((e) => setError(e.message))
  }, [])

  const run = async (kind) => {
    setBusy(kind); setError(''); setCreated(null)
    try {
      setCreated(kind === 'import'
        ? await api.importDataset({ category, split, limit: Number(limit) })
        : await api.capture({ category, ...cam, count: Number(cam.count), defect_ratio: Number(cam.defect_ratio) }))
    } catch (e) { setError(e.message) } finally { setBusy('') }
  }

  if (!data) return error ? <ErrorNote error={error} /> : <div className="text-slate-500">Loading…</div>

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-semibold">MVTec AD Dataset & Camera Simulation</h1>

      {!data.available ? (
        <div className="card text-sm space-y-2">
          <p className="font-medium">No dataset found at <code className="bg-slate-100 px-1">{data.root}</code></p>
          <p>Download MVTec AD and extract it there, or generate the small sample with
            <code className="bg-slate-100 px-1 ml-1">python scripts/make_sample_dataset.py</code>. See <code>docs/dataset.md</code>.</p>
        </div>
      ) : (
        <>
          <div className="card overflow-x-auto">
            <h2 className="font-medium mb-3">Categories found ({data.categories.length})</h2>
            <table className="w-full text-sm">
              <thead className="text-left text-slate-500"><tr><th className="py-2">Category</th><th>Train (good)</th><th>Test (good)</th><th>Test (defective)</th><th>Defect types</th></tr></thead>
              <tbody className="divide-y">
                {data.categories.map((c) => (
                  <tr key={c.name} className={c.name === category ? 'bg-indigo-50' : ''} onClick={() => setCategory(c.name)}>
                    <td className="py-2 font-medium cursor-pointer">{c.name}</td>
                    <td>{c.train_good}</td><td>{c.test_good}</td><td>{c.test_defective}</td>
                    <td className="text-slate-500">{Object.entries(c.defect_types).map(([k, v]) => `${k} (${v})`).join(', ')}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="grid md:grid-cols-2 gap-4">
            <div className="card space-y-3">
              <h2 className="font-medium">Import dataset images</h2>
              <p className="text-sm text-slate-500">Loads images with their ground-truth labels and defect masks.</p>
              <CategorySelect categories={data.categories} value={category} onChange={setCategory} />
              <div className="grid grid-cols-2 gap-3">
                <div><label className="label">Split</label>
                  <select className="input" value={split} onChange={(e) => setSplit(e.target.value)}>
                    <option value="test">test (good + defective)</option><option value="train">train (good only)</option>
                  </select></div>
                <div><label className="label">Max images</label>
                  <input type="number" min="1" max="500" className="input" value={limit} onChange={(e) => setLimit(e.target.value)} /></div>
              </div>
              <button className="btn-primary" disabled={!!busy} onClick={() => run('import')}>{busy === 'import' ? 'Importing…' : 'Import'}</button>
            </div>

            <div className="card space-y-3">
              <h2 className="font-medium">Simulate production camera</h2>
              <p className="text-sm text-slate-500">Captures frames from a virtual line camera with lighting and sensor noise.</p>
              <CategorySelect categories={data.categories} value={category} onChange={setCategory} />
              <div className="grid grid-cols-2 gap-3">
                <div><label className="label">Frames</label>
                  <input type="number" min="1" max="50" className="input" value={cam.count} onChange={(e) => setCam({ ...cam, count: e.target.value })} /></div>
                <div><label className="label">Defect rate ({Math.round(cam.defect_ratio * 100)}%)</label>
                  <input type="range" min="0" max="1" step="0.05" className="w-full" value={cam.defect_ratio} onChange={(e) => setCam({ ...cam, defect_ratio: e.target.value })} /></div>
              </div>
              <div><label className="label">Station</label>
                <input className="input" value={cam.station} onChange={(e) => setCam({ ...cam, station: e.target.value })} /></div>
              <button className="btn-primary" disabled={!!busy} onClick={() => run('camera')}>{busy === 'camera' ? 'Capturing…' : 'Capture'}</button>
            </div>
          </div>
        </>
      )}

      <ErrorNote error={error} />
      {created && (
        <div className="card text-sm flex flex-wrap items-center justify-between gap-3">
          <span>Created batch <b>{created.name}</b> with {created.image_count} images.</span>
          <Link to={`/batches/${created.id}`} className="btn-ghost">Open batch</Link>
        </div>
      )}
    </div>
  )
}

function CategorySelect({ categories, value, onChange }) {
  return (
    <div><label className="label">Category</label>
      <select className="input" value={value} onChange={(e) => onChange(e.target.value)}>
        {categories.map((c) => <option key={c.name}>{c.name}</option>)}
      </select></div>
  )
}
