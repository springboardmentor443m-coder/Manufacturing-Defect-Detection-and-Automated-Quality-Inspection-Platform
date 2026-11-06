import { Suspense, lazy } from 'react'
import { Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { can, useAuth } from './auth.jsx'
import AppShell from './components/AppShell.jsx'
import Logo from './components/Logo.jsx'
import { Skeleton } from './components/ui.jsx'
import Landing from './pages/Landing.jsx'
import Login from './pages/Login.jsx'

// Milestone 4: route-level code splitting — each console page (and recharts) loads on demand,
// so the landing/login pages no longer download the whole app.
const Dashboard = lazy(() => import('./pages/Dashboard.jsx'))
const Upload = lazy(() => import('./pages/Upload.jsx'))
const Batches = lazy(() => import('./pages/Batches.jsx'))
const BatchDetail = lazy(() => import('./pages/BatchDetail.jsx'))
const Dataset = lazy(() => import('./pages/Dataset.jsx'))
const CameraPage = lazy(() => import('./pages/Camera.jsx'))
const Users = lazy(() => import('./pages/Users.jsx'))
const Monitor = lazy(() => import('./pages/Monitor.jsx'))
const Models = lazy(() => import('./pages/Models.jsx'))
const ProcessingLab = lazy(() => import('./pages/ProcessingLab.jsx'))
const Reports = lazy(() => import('./pages/Reports.jsx'))
const Analytics = lazy(() => import('./pages/Analytics.jsx'))
const ReviewQueue = lazy(() => import('./pages/ReviewQueue.jsx'))
const ProductionReport = lazy(() => import('./pages/ProductionReport.jsx'))
const InspectionReport = lazy(() => import('./pages/InspectionReport.jsx'))

const PageFallback = () => (
  <div className="space-y-4"><Skeleton className="h-10 w-72" /><div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-4">{[0, 1, 2, 3].map((i) => <Skeleton key={i} className="h-28 rounded-2xl" />)}</div><Skeleton className="h-80 rounded-2xl" /></div>
)

function Protected({ allow = () => true, children }) {
  const { user } = useAuth()
  const location = useLocation()
  if (!user) return <Navigate to="/login" replace state={{ from: location.pathname }} />
  if (!allow(user)) return <Navigate to="/app" replace />
  return <AppShell><Suspense fallback={<PageFallback />}>{children}</Suspense></AppShell>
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
