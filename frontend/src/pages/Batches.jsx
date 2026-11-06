import { useEffect, useState } from 'react'
import { api } from '../api'
import { ErrorNote } from '../components/ui.jsx'
import { BatchTable } from './Dashboard.jsx'

export default function Batches() {
  const [batches, setBatches] = useState(null)
  const [source, setSource] = useState('')
  const [category, setCategory] = useState('')
  const [error, setError] = useState('')

  useEffect(() => {
    const params = { limit: 200 }
    if (source) params.source = source
    if (category) params.category = category
    api.batches(params).then(setBatches).catch((e) => setError(e.message))
  }, [source, category])

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-semibold">Inspection Batches</h1>
      <div className="flex flex-wrap gap-3">
        <select className="input w-auto" value={source} onChange={(e) => setSource(e.target.value)}>
          <option value="">All sources</option>
          <option value="upload">Upload</option>
          <option value="camera">Camera</option>
          <option value="dataset">Dataset</option>
        </select>
        <input className="input w-48" placeholder="Filter by category" value={category} onChange={(e) => setCategory(e.target.value.trim())} />
      </div>
      <ErrorNote error={error} />
      <div className="card overflow-x-auto">
        {batches ? <BatchTable batches={batches} /> : <div className="text-slate-500 text-sm">Loading…</div>}
      </div>
    </div>
  )
}
