import React, { useEffect } from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter, useNavigate } from 'react-router-dom'
import App from './App.jsx'
import { AuthProvider } from './auth.jsx'
import { ToastProvider } from './components/Toast.jsx'
import RouteProgress from './components/RouteProgress.jsx'
import ShortcutsOverlay from './components/ShortcutsOverlay.jsx'
import { installSpotlight } from './effects.js'
import { ThemeProvider, useTheme } from './theme.jsx'
import './index.css'

installSpotlight()

const GOTO = { d: '/app', b: '/app/batches', a: '/app/analytics', r: '/app/review', m: '/app/monitor', p: '/app/production', u: '/app/upload', c: '/app/camera' }

/** App-wide keys: T = theme, "G then letter" = go to page (like GitHub). */
function GlobalKeys() {
  const { toggle } = useTheme()
  const navigate = useNavigate()
  useEffect(() => {
    let g = 0
    const onKey = (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey || e.target.closest?.('input, textarea, select, [contenteditable], [role="dialog"]')) return
      const k = e.key.toLowerCase()
      if (Date.now() - g < 900 && GOTO[k]) { navigate(GOTO[k]); g = 0; return }
      if (k === 'g') { g = Date.now(); return }
      if (k === 't') toggle()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [toggle, navigate])
  return null
}

ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <ThemeProvider>
      <BrowserRouter>
        <AuthProvider>
          <ToastProvider>
            <RouteProgress />
            <GlobalKeys />
            <ShortcutsOverlay />
            <App />
          </ToastProvider>
        </AuthProvider>
      </BrowserRouter>
    </ThemeProvider>
  </React.StrictMode>,
)
