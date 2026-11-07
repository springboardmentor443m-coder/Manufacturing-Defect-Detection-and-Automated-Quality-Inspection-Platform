import { useCallback, useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { Ban, CheckCheck, ClipboardCheck, ThumbsUp, Wrench } from 'lucide-react'
import { api } from '../api'
import { useToast } from '../components/Toast.jsx'
import { confetti } from '../effects.js'
import { AuthImage, DecisionBadge, EmptyState, ErrorNote, LabelBadge, PageHeader, SeverityBadge, Skeleton, fmtDate, fmtType } from '../components/ui.jsx'

const ACTIONS = [
  ['pass', 'Pass', ThumbsUp, 'btn-ghost hover:border-pass/50 hover:text-pass'],
  ['accept', 'Accept', CheckCheck, 'btn-ghost hover:border-emerald-400/50 hover:text-emerald-300'],
  ['rework', 'Rework', Wrench, 'btn-ghost hover:border-orange-400/50 hover:text-orange-300'],
  ['reject', 'Reject', Ban, 'btn-ghost hover:border-fail/50 hover:text-fail'],
]

export default function ReviewQueue() {
  const toast = useToast()
  const [state, setState] = useState('pending')
  const [items, setItems] = useState(null)
  const [active, setActive] = useState(0)
  const [note, setNote] = useState('')
  const [error, setError] = useState('')

  const load = useCallback(() => { setItems(null); api.reviewQueue({ state }).then((x) => { setItems(x); setActive(0) }).catch((e) => setError(e.message)) }, [state])
  useEffect(() => { load() }, [load])

  const decide = async (decision) => {
    const it = items[active]
    try {
      await api.review(it.id, decision, note)
      toast(`Marked ${decision.toUpperCase()}`, { desc: `${it.original_filename} · ${fmtType(it.assessment.defect_type)}` })
      setNote('')
      if (items.length === 1) { confetti(); toast('Review queue cleared', { desc: 'Every held part has a final decision. Lots can be released.' }) }
      setItems((xs) => xs.filter((x) => x.id !== it.id))
      setActive((a) => Math.max(0, Math.min(a, items.length - 2)))
    } catch (e) { toast('Review failed', { type: 'error', desc: e.message }) }
  }

  useEffect(() => {
    if (state !== 'pending' || !items?.length) return
    const onKey = (e) => {
      if (e.target.tagName === 'TEXTAREA') return
      const map = { 1: 'pass', 2: 'accept', 3: 'rework', 4: 'reject' }
      if (map[e.key]) decide(map[e.key])
      if (e.key === 'ArrowDown' || e.key === 'j') setActive((a) => Math.min(a + 1, items.length - 1))
      if (e.key === 'ArrowUp' || e.key === 'k') setActive((a) => Math.max(a - 1, 0))
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }) // eslint-disable-line react-hooks/exhaustive-deps

  const it = items?.[active]
  const a = it?.assessment

  return (
    <>
      <PageHeader eyebrow="Quality control" title="Manual review queue"
        desc="Parts held because the model's confidence was below 70, as the severity framework requires. Check the evidence and record the final decision. Each sign-off is logged with your name."
        actions={<div className="flex rounded-xl border border-ink-700 bg-ink-900 p-1">
          {[['pending', 'Pending'], ['resolved', 'Resolved']].map(([k, l]) => (
            <button key={k} onClick={() => setState(k)} className={`rounded-lg px-3 py-1.5 text-sm ${state === k ? 'bg-ink-700 text-slate-50' : 'text-slate-400'}`}>{l}</button>
          ))}
        </div>} />
      <ErrorNote error={error} />
      {!items ? <Skeleton className="h-96 rounded-2xl" /> : items.length === 0 ? (
        <div className="panel"><EmptyState icon={ClipboardCheck} title={state === 'pending' ? 'Queue is clear' : 'No resolved reviews yet'} desc={state === 'pending' ? 'Every low-confidence part has been reviewed.' : ''} /></div>
      ) : (
        <div className="grid gap-5 xl:grid-cols-[340px_1fr]">
          <ul className="panel max-h-[75vh] divide-y divide-ink-700/70 overflow-y-auto">
            {items.map((x, i) => (
              <li key={x.id}>
                <button onClick={() => setActive(i)} className={`flex w-full items-center gap-3 p-3 text-left transition ${i === active ? 'bg-signal/10' : 'hover:bg-ink-800/60'}`}>
                  <AuthImage path={`/images/${x.id}/thumb`} className="h-12 w-12 shrink-0 rounded-lg object-cover" />
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm text-slate-200">{fmtType(x.assessment.defect_type)} <span className="font-mono text-xs text-slate-500">· {x.product_category}</span></div>
                    <div className="mt-1 flex gap-1"><SeverityBadge level={x.assessment.severity_level} score={x.assessment.severity_score} />{state === 'resolved' && <DecisionBadge assessment={x.assessment} />}</div>
                  </div>
                  <span className={`font-mono text-xs ${x.assessment.confidence_score < 50 ? 'text-fail' : 'text-warn'}`}>{Math.round(x.assessment.confidence_score)}</span>
                </button>
              </li>
            ))}
          </ul>

          {it && (
            <div className="panel overflow-hidden">
              <div data-theme="dark" className="grid gap-px bg-ink-700 lg:grid-cols-2">
                <div className="relative bg-ink-950 p-3">
                  <AuthImage key={it.id} path={`/images/${it.id}/file`} className="mx-auto max-h-[52vh] rounded-lg" />
                  <div className="absolute left-5 top-5 rounded bg-ink-950/80 px-2 py-0.5 font-mono text-[10px] text-slate-400">image</div>
                </div>
                <div className="relative bg-ink-950 p-3">
                  <div className="relative mx-auto w-fit">
                    <AuthImage key={`b${it.id}`} path={`/images/${it.id}/file`} className="max-h-[52vh] rounded-lg opacity-60 grayscale" />
                    <AuthImage key={`h${it.id}`} path={`/images/${it.id}/heatmap`} className="absolute inset-0 h-full w-full rounded-lg" />
                  </div>
                  <div className="absolute left-5 top-5 rounded bg-ink-950/80 px-2 py-0.5 font-mono text-[10px] text-slate-400">anomaly heatmap</div>
                </div>
              </div>
              <div className="grid gap-5 p-5 lg:grid-cols-2">
                <div>
                  <div className="flex flex-wrap items-center gap-2"><SeverityBadge level={a.severity_level} score={a.severity_score} /><LabelBadge label={it.ground_truth_label} /></div>
                  <div className="mt-3 text-sm text-slate-300">Suggested: <span className="font-mono uppercase text-slate-100">{a.proposed_decision}</span></div>
                  <div className="mt-1 text-xs text-slate-500">{a.action}</div>
                  <div className="mt-4 text-[11px] uppercase tracking-wider text-slate-500">Classifier: top candidates</div>
                  <ul className="mt-2 space-y-1.5">
                    {a.type_top.map((t) => (
                      <li key={t.type}>
                        <div className="flex justify-between text-xs"><span className="text-slate-300">{fmtType(t.type)}</span><span className="font-mono text-slate-400">{(t.p * 100).toFixed(0)}%</span></div>
                        <div className="mt-1 h-1.5 rounded-full bg-ink-700"><div className="h-full rounded-full bg-fuchsia-400" style={{ width: `${t.p * 100}%` }} /></div>
                      </li>
                    ))}
                  </ul>
                  <div className="mt-4 grid grid-cols-4 gap-1.5 text-center text-[10px]">
                    {[['Size', a.size_score], ['Location', a.location_score], ['Type', a.type_score], ['Confidence', a.confidence_score]].map(([k, v]) => (
                      <div key={k} className={`rounded-lg py-1.5 ${k === 'Confidence' ? 'bg-warn/10' : 'bg-ink-800'}`}><div className="text-slate-500">{k}</div><div className="font-mono text-sm text-slate-100">{Math.round(v)}</div></div>
                    ))}
                  </div>
                </div>
                <div>
                  {state === 'pending' ? (<>
                    <label className="label" htmlFor="note">Reviewer note (optional)</label>
                    <textarea id="note" rows={3} className="input resize-none" placeholder="e.g. chip on rim confirmed under magnifier" value={note} onChange={(e) => setNote(e.target.value)} />
                    <div className="mt-3 grid grid-cols-2 gap-2">
                      {ACTIONS.map(([d, l, Icon, cls], i) => <button key={d} onClick={() => decide(d)} className={`${cls} py-2.5`}><Icon size={15} />{l}<span className="kbd ml-auto">{i + 1}</span></button>)}
                    </div>
                    <p className="mt-3 text-[11px] text-slate-500">Keyboard: <span className="kbd">1</span>–<span className="kbd">4</span> to decide, <span className="kbd">↑</span><span className="kbd">↓</span> to move between parts.</p>
                  </>) : (
                    <div className="rounded-xl border border-ink-700 p-4 text-sm">
                      <div className="flex items-center gap-2">Final decision <DecisionBadge assessment={a} size="lg" /></div>
                      <div className="mt-2 text-slate-400">by {it.reviewed_by || '—'} · {a.reviewed_at ? fmtDate(a.reviewed_at) : ''}</div>
                      {a.review_note && <div className="mt-2 rounded-lg bg-ink-800 p-2 text-slate-300">“{a.review_note}”</div>}
                    </div>
                  )}
                  <Link to={`/app/batches/${it.batch_id}?image=${it.id}`} className="mt-4 inline-block text-xs text-signal hover:underline">Open in batch #{it.batch_id} →</Link>
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </>
  )
}
