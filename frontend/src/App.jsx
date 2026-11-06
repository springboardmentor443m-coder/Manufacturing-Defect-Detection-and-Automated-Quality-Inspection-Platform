import { NavLink, Navigate, Route, Routes } from 'react-router-dom'
import { ROLE_LABELS, can, useAuth } from './auth.jsx'
import Login from './pages/Login.jsx'
import Dashboard from './pages/Dashboard.jsx'
import Upload from './pages/Upload.jsx'
import Batches from './pages/Batches.jsx'
import BatchDetail from './pages/BatchDetail.jsx'
import Dataset from './pages/Dataset.jsx'
import Users from './pages/Users.jsx'

function Layout({ children }) {
  const { user, logout } = useAuth()
  const links = [
    { to: '/', label: 'Dashboard', show: true },
    { to: '/upload', label: 'Upload Images', show: can.inspect(user) },
    { to: '/dataset', label: 'Dataset & Camera', show: can.inspect(user) },
    { to: '/batches', label: 'Inspection Batches', show: true },
    { to: '/users', label: 'Users', show: can.manageUsers(user) },
  ]
  return (
    <div className="min-h-screen md:flex">
      <aside className="md:w-60 bg-slate-900 text-slate-200 md:min-h-screen flex md:flex-col">
        <div className="px-5 py-4 font-semibold text-white text-lg">VisionInspect <span className="text-indigo-400">AI</span></div>
        <nav className="flex md:flex-col overflow-x-auto px-2 gap-1 flex-1">
          {links.filter((l) => l.show).map((l) => (
            <NavLink key={l.to} to={l.to} end={l.to === '/'}
              className={({ isActive }) => `whitespace-nowrap rounded-lg px-3 py-2 text-sm ${isActive ? 'bg-indigo-600 text-white' : 'hover:bg-slate-800'}`}>
              {l.label}
            </NavLink>
          ))}
          <button onClick={logout} className="md:hidden whitespace-nowrap px-3 py-2 text-sm text-slate-400">Sign out</button>
        </nav>
        <div className="hidden md:block px-5 py-4 border-t border-slate-800 text-sm">
          <div className="text-white">{user.full_name}</div>
          <div className="text-slate-400 text-xs">{ROLE_LABELS[user.role]}</div>
          <button onClick={logout} className="mt-3 text-xs text-slate-400 hover:text-white">Sign out</button>
        </div>
      </aside>
      <main className="flex-1 p-4 md:p-8 max-w-7xl">{children}</main>
    </div>
  )
}

function Guard({ allow, children }) {
  const { user } = useAuth()
  return allow(user) ? children : <Navigate to="/" replace />
}

export default function App() {
  const { user, loading } = useAuth()
  if (loading) return <div className="p-10 text-slate-500">Loading…</div>
  if (!user) return <Login />
  return (
    <Layout>
      <Routes>
        <Route path="/" element={<Dashboard />} />
        <Route path="/upload" element={<Guard allow={can.inspect}><Upload /></Guard>} />
        <Route path="/dataset" element={<Guard allow={can.inspect}><Dataset /></Guard>} />
        <Route path="/batches" element={<Batches />} />
        <Route path="/batches/:id" element={<BatchDetail />} />
        <Route path="/users" element={<Guard allow={can.manageUsers}><Users /></Guard>} />
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </Layout>
  )
}
