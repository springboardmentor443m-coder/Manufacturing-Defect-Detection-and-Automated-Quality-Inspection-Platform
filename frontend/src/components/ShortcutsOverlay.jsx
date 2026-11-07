import { useEffect, useState } from 'react'
import { Keyboard, X } from 'lucide-react'

const GROUPS = [
  ['Anywhere', [['Ctrl', 'K'], 'Command palette'], [['?'], 'This help'], [['T'], 'Toggle light / dark mode'], [['G', 'D'], 'Go to dashboard'], [['G', 'B'], 'Go to batches'], [['G', 'A'], 'Go to analytics'], [['G', 'R'], 'Go to review queue']],
  ['Image viewer', [['←', '→'], 'Previous / next image'], [['H'], 'Heatmap overlay'], [['M'], 'Ground-truth mask'], [['+', '−'], 'Zoom'], [['Esc'], 'Close']],
  ['Review queue', [['1'], 'Pass'], [['2'], 'Accept'], [['3'], 'Rework'], [['4'], 'Reject'], [['↑', '↓'], 'Previous / next part']],
]

/** Press "?" anywhere for the list of keyboard shortcuts. */
export default function ShortcutsOverlay() {
  const [open, setOpen] = useState(false)
  useEffect(() => {
    const onKey = (e) => {
      if (e.target.closest?.('input, textarea, select, [contenteditable]')) return
      if (e.key === '?') { e.preventDefault(); setOpen((o) => !o) }
      if (e.key === 'Escape') setOpen(false)
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])
  if (!open) return null
  return (
    <div className="fixed inset-0 z-[70] flex items-center justify-center p-4" onClick={() => setOpen(false)}>
      <div className="absolute inset-0 bg-black/50 backdrop-blur-sm" />
      <div className="relative w-full max-w-2xl panel p-6 animate-popIn" onClick={(e) => e.stopPropagation()} role="dialog" aria-label="Keyboard shortcuts">
        <div className="flex items-center justify-between">
          <h2 className="flex items-center gap-2 text-lg font-semibold"><Keyboard size={18} className="text-signal" />Keyboard shortcuts</h2>
          <button onClick={() => setOpen(false)} className="rounded-lg p-1.5 text-slate-400 hover:bg-ink-800" aria-label="Close"><X size={16} /></button>
        </div>
        <div className="mt-5 grid gap-6 sm:grid-cols-3">
          {GROUPS.map(([title, ...rows]) => (
            <div key={title}>
              <div className="mb-2 text-[11px] font-mono uppercase tracking-[.2em] text-signal">{title}</div>
              <ul className="space-y-2">
                {rows.map(([keys, label]) => (
                  <li key={label} className="flex items-center justify-between gap-3 text-sm">
                    <span className="text-slate-300">{label}</span>
                    <span className="flex shrink-0 gap-1">{keys.map((k) => <span key={k} className="kbd text-[11px]">{k}</span>)}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>
    </div>
  )
}
