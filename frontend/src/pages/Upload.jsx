import { useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../api'
import { ErrorNote } from '../components/ui.jsx'

const ACCEPT = '.png,.jpg,.jpeg,.bmp,.tif,.tiff'

export default function Upload() {
  const [files, setFiles] = useState([])
  const [category, setCategory] = useState('')
  const [name, setName] = useState('')
  const [drag, setDrag] = useState(false)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [result, setResult] = useState(null)

  const addFiles = (list) => setFiles((prev) => [...prev, ...Array.from(list)].slice(0, 100))

  const submit = async (e) => {
    e.preventDefault()
    if (!files.length) return setError('Choose at least one image')
    setBusy(true); setError(''); setResult(null)
    const form = new FormData()
    form.append('product_category', category)
    form.append('batch_name', name)
    files.forEach((f) => form.append('files', f))
    try {
      setResult(await api.upload(form))
      setFiles([])
    } catch (err) { setError(err.message) } finally { setBusy(false) }
  }

  return (
    <div className="space-y-6 max-w-3xl">
      <h1 className="text-2xl font-semibold">Upload Product Images</h1>
      <form onSubmit={submit} className="card space-y-4">
        <div className="grid sm:grid-cols-2 gap-4">
          <div>
            <label className="label" htmlFor="cat">Product category</label>
            <input id="cat" className="input" placeholder="e.g. bottle, screw, pcb" value={category} onChange={(e) => setCategory(e.target.value)} required />
          </div>
          <div>
            <label className="label" htmlFor="bname">Batch name (optional)</label>
            <input id="bname" className="input" placeholder="e.g. Line 2 – morning shift" value={name} onChange={(e) => setName(e.target.value)} />
          </div>
        </div>

        <label
          onDragOver={(e) => { e.preventDefault(); setDrag(true) }}
          onDragLeave={() => setDrag(false)}
          onDrop={(e) => { e.preventDefault(); setDrag(false); addFiles(e.dataTransfer.files) }}
          className={`block border-2 border-dashed rounded-xl p-8 text-center cursor-pointer ${drag ? 'border-indigo-500 bg-indigo-50' : 'border-slate-300'}`}
        >
          <input type="file" multiple accept={ACCEPT} className="hidden" onChange={(e) => addFiles(e.target.files)} />
          <div className="font-medium">Drop images here or click to browse</div>
          <div className="text-xs text-slate-500 mt-1">PNG, JPG, BMP, TIFF · up to 100 files · 15 MB each</div>
        </label>

        {files.length > 0 && (
          <div className="text-sm">
            <div className="flex justify-between mb-1"><span>{files.length} file(s) selected</span>
              <button type="button" className="text-rose-600" onClick={() => setFiles([])}>Clear</button></div>
            <ul className="max-h-40 overflow-auto text-slate-500">{files.map((f, i) => <li key={i}>{f.name}</li>)}</ul>
          </div>
        )}

        <ErrorNote error={error} />
        <button className="btn-primary" disabled={busy}>{busy ? 'Uploading & validating…' : 'Upload batch'}</button>
      </form>

      {result && (
        <div className="card space-y-2">
          <h2 className="font-medium">Upload complete</h2>
          <p className="text-sm">
            <span className="text-emerald-600 font-medium">{result.accepted} accepted</span>,{' '}
            <span className="text-rose-600 font-medium">{result.rejected} rejected</span>
            {result.duplicates.length > 0 && <>, {result.duplicates.length} duplicate(s) skipped</>}
          </p>
          <Link className="btn-ghost" to={`/batches/${result.batch.id}`}>Open batch “{result.batch.name}”</Link>
        </div>
      )}
    </div>
  )
}
