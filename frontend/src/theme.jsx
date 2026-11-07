import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'

/**
 * Dark / light theme.
 * - Initial value: saved choice, else the OS preference (index.html sets it before first paint, so no flash).
 * - toggle(event): circular "ripple" reveal from the click point using the View Transitions API,
 *   with a cross-fade fallback where it isn't supported or motion is reduced.
 */
const ThemeContext = createContext({ theme: 'dark', toggle: () => {}, setTheme: () => {} })
const KEY = 'vi_theme'

const current = () => document.documentElement.dataset.theme || 'dark'

function apply(theme) {
  document.documentElement.dataset.theme = theme
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', theme === 'light' ? '#F6F8FB' : '#07090D')
  try { localStorage.setItem(KEY, theme) } catch { /* storage blocked */ }
}

export function ThemeProvider({ children }) {
  const [theme, setThemeState] = useState(current)

  const setTheme = useCallback((next, evt) => {
    if (next === current()) return
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches
    if (!document.startViewTransition || reduce) {
      document.documentElement.classList.add('theme-anim')
      apply(next); setThemeState(next)
      setTimeout(() => document.documentElement.classList.remove('theme-anim'), 400)
      return
    }
    const x = evt?.clientX ?? window.innerWidth - 60
    const y = evt?.clientY ?? 32
    const r = Math.hypot(Math.max(x, window.innerWidth - x), Math.max(y, window.innerHeight - y))
    const t = document.startViewTransition(() => { apply(next); setThemeState(next) })
    t.ready.then(() => {
      document.documentElement.animate(
        { clipPath: [`circle(0px at ${x}px ${y}px)`, `circle(${r}px at ${x}px ${y}px)`] },
        { duration: 550, easing: 'cubic-bezier(.4,0,.2,1)', pseudoElement: '::view-transition-new(root)' },
      )
    }).catch(() => {})
  }, [])

  const toggle = useCallback((evt) => setTheme(current() === 'dark' ? 'light' : 'dark', evt), [setTheme])

  // Follow OS changes until the user picks a theme explicitly
  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: light)')
    const onChange = (e) => {
      let saved = null
      try { saved = localStorage.getItem(KEY) } catch { /* ignore */ }
      if (!saved) { const t = e.matches ? 'light' : 'dark'; document.documentElement.dataset.theme = t; setThemeState(t) }
    }
    mq.addEventListener('change', onChange)
    return () => mq.removeEventListener('change', onChange)
  }, [])

  const value = useMemo(() => ({ theme, toggle, setTheme }), [theme, toggle, setTheme])
  return <ThemeContext.Provider value={value}>{children}</ThemeContext.Provider>
}

export const useTheme = () => useContext(ThemeContext)

/** Colours for Recharts (SVG attributes can't read CSS variables). */
export function useChartTheme() {
  const { theme } = useTheme()
  return useMemo(() => (theme === 'light'
    ? { grid: '#E2E8F0', axis: '#94A3B8', axisLabel: '#475569', signal: '#0E7490', signalSoft: '#0891B2', text: '#0F172A', muted: '#64748B',
        tooltip: { contentStyle: { background: '#FFFFFF', border: '1px solid #E2E8F0', borderRadius: 12, fontSize: 12, color: '#0F172A', boxShadow: '0 10px 30px -12px rgba(15,23,42,.25)' },
          itemStyle: { color: '#0F172A' }, labelStyle: { color: '#64748B' }, cursor: { fill: 'rgba(14,116,144,.06)' } },
        track: '#E2E8F0', ref: '#0F172A', dotStroke: '#FFFFFF' }
    : { grid: '#1B2430', axis: '#3A4658', axisLabel: '#94A3B8', signal: '#22D3EE', signalSoft: '#67E8F9', text: '#E2E8F0', muted: '#94A3B8',
        tooltip: { contentStyle: { background: '#0F141B', border: '1px solid #263142', borderRadius: 12, fontSize: 12, color: '#E2E8F0' },
          itemStyle: { color: '#E2E8F0' }, labelStyle: { color: '#94A3B8' }, cursor: { fill: 'rgba(34,211,238,.06)' } },
        track: '#1B2430', ref: '#F8FAFC', dotStroke: '#0B0F15' }), [theme])
}

/** Axis props for Recharts in the current theme. */
export function useAxis() {
  const c = useChartTheme()
  return useMemo(() => ({ stroke: c.axis, fontSize: 11, tickLine: false, axisLine: false, tick: { fill: c.muted } }), [c])
}
