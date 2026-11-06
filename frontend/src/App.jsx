import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { can, useAuth } from './auth.jsx'
import AppShell from './components/AppShell.jsx'
import Logo from './components/Logo.jsx'
import Landing from './pages/Landing.jsx'
import Login from './pages/Login.jsx'
import Dashboard from './pages/Dashboard.jsx'
import Upload from './pages/Upload.jsx'
import Batches from './pages/Batches.jsx'
import BatchDetail from './pages/BatchDetail.jsx'
import Dataset from './pages/Dataset.jsx'
import CameraPage from './pages/Camera.jsx'
import Users from './pages/Users.jsx'
import Monitor from './pages/Monitor.jsx'
import Models from './pages/Models.jsx'
import ProcessingLab from './pages/ProcessingLab.jsx'
import Reports from './pages/Reports.jsx'
import Analytics from './pages/Analytics.jsx'
import ReviewQueue from './pages/ReviewQueue.jsx'
import ProductionReport from './pages/ProductionReport.jsx'
import InspectionReport from './pages/InspectionReport.jsx'

function Protected({ allow = () => true, children }) {
  const { user } = useAuth()
  const location = useLocation()
  if (!user) return <Navigate to="/login" replace state={{ from: location.pathname }} />
  if (!allow(user)) return <Navigate to="/app" replace />
  return <AppShell>{children}</AppShell>
}

export default function App() {
  const { loading, offline, retry, logout } = useAuth()
  if (loading) {
    return <div className="grid min-h-screen place-items-center"><div className="animate-pulse"><Logo size={40} /></div></div>
  }
  if (offline) {
    return (
      <div className="grid min-h-screen place-items-center px-4">
        <div className="panel max-w-sm p-8 text-center">
          <Logo size={36} />
          <h1 className="mt-6 text-lg font-semibold">Can't reach the server</h1>
          <p className="mt-2 text-sm text-slate-400">The VisionInspect backend isn't responding. It may be restarting. You're still signed in.</p>
          <div className="mt-6 flex justify-center gap-2">
            <button className="btn-primary" onClick={retry}>Try again</button>
            <button className="btn-ghost" onClick={logout}>Sign out</button>
          </div>
        </div>
      </div>
    )
  }
  return (
    <Routes>
      <Route path="/" element={<Landing />} />
      <Route path="/login" element={<Login />} />
      <Route path="/app" element={<Protected><Dashboard /></Protected>} />
      <Route path="/app/batches" element={<Protected><Batches /></Protected>} />
      <Route path="/app/batches/:id" element={<Protected><BatchDetail /></Protected>} />
      <Route path="/app/upload" element={<Protected allow={can.inspect}><Upload /></Protected>} />
      <Route path="/app/dataset" element={<Protected allow={can.inspect}><Dataset /></Protected>} />
      <Route path="/app/camera" element={<Protected allow={can.inspect}><CameraPage /></Protected>} />
      <Route path="/app/users" element={<Protected allow={can.manageUsers}><Users /></Protected>} />
      <Route path="/app/monitor" element={<Protected><Monitor /></Protected>} />
      <Route path="/app/models" element={<Protected><Models /></Protected>} />
      <Route path="/app/processing" element={<Protected><ProcessingLab /></Protected>} />
      <Route path="/app/reports" element={<Protected><Reports /></Protected>} />
      <Route path="/app/analytics" element={<Protected><Analytics /></Protected>} />
      <Route path="/app/review" element={<Protected><ReviewQueue /></Protected>} />
      <Route path="/app/production" element={<Protected><ProductionReport /></Protected>} />
      <Route path="/app/batches/:id/report" element={<Protected><InspectionReport /></Protected>} />
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  )
}
