import { useEffect, useState } from 'react'
import { useLocation } from 'react-router-dom'

/** Thin animated bar at the top of the page on every navigation (YouTube/GitHub style). */
export default function RouteProgress() {
  const { pathname } = useLocation()
  const [key, setKey] = useState(0)
  const [done, setDone] = useState(true)
  useEffect(() => {
    setDone(false); setKey((k) => k + 1)
    const t = setTimeout(() => setDone(true), 450)
    return () => clearTimeout(t)
  }, [pathname])
  return (
    <div className="pointer-events-none fixed inset-x-0 top-0 z-[60] h-0.5">
      <div key={key} className={`h-full origin-left bg-gradient-to-r from-signal via-indigo-400 to-fuchsia-400 shadow-glow transition-opacity duration-300 ${done ? 'opacity-0' : 'opacity-100 animate-progress'}`}
        style={done ? { transform: 'scaleX(1)' } : undefined} />
    </div>
  )
}
