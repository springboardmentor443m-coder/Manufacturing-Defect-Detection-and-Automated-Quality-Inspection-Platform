import { Moon, Sun } from 'lucide-react'
import { useTheme } from '../theme.jsx'

/** Sun/moon switch: icon spins in, the page changes theme with a circular reveal from the click. */
export default function ThemeToggle({ className = '' }) {
  const { theme, toggle } = useTheme()
  const dark = theme === 'dark'
  return (
    <button onClick={(e) => toggle(e)} aria-label={`Switch to ${dark ? 'light' : 'dark'} mode`} title={`${dark ? 'Light' : 'Dark'} mode (T)`}
      className={`group relative grid h-9 w-9 place-items-center overflow-hidden rounded-xl border border-ink-600 bg-ink-850 text-slate-300 transition hover:border-signal/50 hover:text-signal hover:shadow-glow ${className}`}>
      <span key={theme} className="animate-spinIn">{dark ? <Moon size={16} /> : <Sun size={17} />}</span>
    </button>
  )
}
