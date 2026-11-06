import { useEffect, useState } from 'react'
import { api } from '../api'
import { ROLE_LABELS, useAuth } from '../auth.jsx'
import { ErrorNote, fmtDate } from '../components/ui.jsx'

const EMPTY = { full_name: '', email: '', role: 'quality_engineer', password: '' }

export default function Users() {
  const { user: me } = useAuth()
  const [users, setUsers] = useState([])
  const [form, setForm] = useState(EMPTY)
  const [error, setError] = useState('')

  const load = () => api.users().then(setUsers).catch((e) => setError(e.message))
  useEffect(() => { load() }, [])

  const create = async (e) => {
    e.preventDefault(); setError('')
    try { await api.createUser(form); setForm(EMPTY); load() } catch (err) { setError(err.message) }
  }
  const update = async (id, patch) => {
    setError('')
    try { await api.updateUser(id, patch); load() } catch (err) { setError(err.message) }
  }

  return (
    <div className="space-y-6">
      <h1 className="text-2xl font-semibold">User & Role Management</h1>

      <form onSubmit={create} className="card grid sm:grid-cols-2 lg:grid-cols-5 gap-3 items-end">
        <div><label className="label">Full name</label><input className="input" value={form.full_name} onChange={(e) => setForm({ ...form, full_name: e.target.value })} required /></div>
        <div><label className="label">Email</label><input type="email" className="input" value={form.email} onChange={(e) => setForm({ ...form, email: e.target.value })} required /></div>
        <div><label className="label">Role</label>
          <select className="input" value={form.role} onChange={(e) => setForm({ ...form, role: e.target.value })}>
            {Object.entries(ROLE_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
          </select></div>
        <div><label className="label">Password (min 8)</label><input type="password" minLength={8} className="input" value={form.password} onChange={(e) => setForm({ ...form, password: e.target.value })} required /></div>
        <button className="btn-primary">Add user</button>
      </form>

      <ErrorNote error={error} />

      <div className="card overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="text-left text-slate-500"><tr><th className="py-2">Name</th><th>Email</th><th>Role</th><th>Status</th><th>Created</th></tr></thead>
          <tbody className="divide-y">
            {users.map((u) => (
              <tr key={u.id}>
                <td className="py-2 font-medium">{u.full_name}{u.id === me.id && <span className="text-xs text-slate-400"> (you)</span>}</td>
                <td>{u.email}</td>
                <td>
                  <select className="input py-1 w-auto" value={u.role} disabled={u.id === me.id} onChange={(e) => update(u.id, { role: e.target.value })}>
                    {Object.entries(ROLE_LABELS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
                  </select>
                </td>
                <td>
                  <button disabled={u.id === me.id} onClick={() => update(u.id, { is_active: !u.is_active })}
                    className={`badge ${u.is_active ? 'bg-emerald-100 text-emerald-700' : 'bg-slate-200 text-slate-600'}`}>
                    {u.is_active ? 'active' : 'disabled'}
                  </button>
                </td>
                <td className="text-slate-500">{fmtDate(u.created_at)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}
