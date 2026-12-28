import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import {
  Activity, ArrowRight, BarChart3, Camera, CheckCircle2, Cpu, Crosshair, Database, Gauge, Layers, MousePointerClick, ScanLine, ShieldCheck, Sparkles, Tags,
} from 'lucide-react'
import { useAuth } from '../auth.jsx'
import Logo from '../components/Logo.jsx'
import ThemeToggle from '../components/ThemeToggle.jsx'
import { useCountOnView, useReveal } from '../effects.js'

const MODULES = [
  { icon: ShieldCheck, title: 'User management', desc: 'Separate accounts for quality engineers and supervisors, with JWT login and role-based access.' },
  { icon: Camera, title: 'Image acquisition', desc: 'Batch upload and automatic checks for format, resolution, blur and exposure. The camera page is clearly marked as a benchmark simulator.' },
  { icon: ScanLine, title: 'Image processing', desc: 'Noise removal, contrast enhancement and feature extraction before images reach the model, plus quality reports.' },
  { icon: Crosshair, title: 'Defect detection', desc: 'PatchCore anomaly detection that learns from defect-free parts only and outlines each defect with a heatmap and boxes.' },
  { icon: Tags, title: 'Classification & severity', desc: "Names the defect type and scores it 0–100 from its size, location, type and the model's confidence." },
  { icon: Gauge, title: 'Quality control', desc: 'Automatic pass/fail decisions, a manual review queue, lot disposition and printable inspection reports.' },
  { icon: BarChart3, title: 'Manufacturing analytics', desc: 'Defect Pareto, severity mix, control charts with trend alerts, and production quality reports.' },
]

const STEPS = [
  { icon: Camera, title: 'Capture', desc: 'Images come from uploads or the labelled MVTec AD benchmark.' },
  { icon: Cpu, title: 'Detect', desc: 'Computer vision models find and outline any defect.' },
  { icon: Layers, title: 'Score', desc: 'Each defect is classified and given a severity level from Low to Critical.' },
  { icon: Activity, title: 'Decide', desc: 'The part passes or fails, and the results feed into line analytics.' },
]

// Validated on the full MVTec AD test split — docs/VALIDATION_REPORT.md
const RESULTS = [
  { value: 98.9, suffix: '%', decimals: 1, label: 'mAP across 15 products' },
  { value: 3.2, suffix: '%', decimals: 1, label: 'false-alarm rate' },
  { value: 86.6, suffix: '%', decimals: 1, label: 'parts decided automatically' },
  { value: 118, suffix: ' ms', decimals: 0, label: 'per image on a laptop CPU' },
]

const CATEGORIES = ['bottle', 'cable', 'capsule', 'carpet', 'grid', 'hazelnut', 'leather', 'metal_nut', 'pill', 'screw', 'tile', 'toothbrush', 'transistor', 'wood', 'zipper']

export default function Landing() {
  const { user } = useAuth()
  const [scrolled, setScrolled] = useState(false)
  const pageRef = useReveal()
  useEffect(() => {
    const on = () => setScrolled(window.scrollY > 10)
    window.addEventListener('scroll', on, { passive: true }); return () => window.removeEventListener('scroll', on)
  }, [])
  const cta = user ? { to: '/app', label: 'Open console' } : { to: '/login', label: 'Sign in' }

  return (
    <div ref={pageRef} className="relative min-h-screen overflow-x-hidden">
      {/* animated backdrop */}
      <div className="pointer-events-none absolute inset-0 grid-bg [mask-image:radial-gradient(ellipse_at_top,black_30%,transparent_70%)]" aria-hidden="true" />
      <div className="pointer-events-none absolute -top-40 left-1/3 h-[520px] w-[620px] rounded-full bg-signal/15 blur-[120px] animate-drift" aria-hidden="true" />
      <div className="pointer-events-none absolute top-40 right-0 h-[420px] w-[520px] rounded-full bg-indigo-500/15 blur-[120px] animate-drift [animation-delay:-6s]" aria-hidden="true" />
      <div className="pointer-events-none absolute top-[60%] left-[-10%] h-[380px] w-[480px] rounded-full bg-fuchsia-500/10 blur-[120px] animate-drift [animation-delay:-12s]" aria-hidden="true" />

      {/* nav */}
      <header className={`sticky top-0 z-30 transition-all duration-300 ${scrolled ? 'border-b border-ink-700 bg-ink-950/75 backdrop-blur-xl shadow-panel' : ''}`}>
        <div className="mx-auto flex h-16 max-w-6xl items-center gap-8 px-4 sm:px-6">
          <Logo />
          <nav className="hidden md:flex gap-6 text-sm text-slate-400">
            {[['#workflow', 'Workflow'], ['#results', 'Results'], ['#platform', 'Platform'], ['#severity', 'Severity model'], ['#dataset', 'Dataset']].map(([h, l]) => (
              <a key={h} href={h} className="relative py-1 transition-colors hover:text-slate-100 after:absolute after:inset-x-0 after:-bottom-0.5 after:h-px after:origin-left after:scale-x-0 after:bg-signal after:transition-transform hover:after:scale-x-100">{l}</a>
            ))}
          </nav>
          <div className="ml-auto flex items-center gap-2">
            <ThemeToggle />
            <Link to={cta.to} className="btn-primary">{cta.label}<ArrowRight size={15} /></Link>
          </div>
        </div>
      </header>

      {/* hero */}
      <section className="relative mx-auto grid max-w-7xl items-center gap-12 px-4 pb-20 pt-14 sm:px-6 lg:grid-cols-[1.1fr_1fr] lg:pt-20">
        <div>
          <div className="animate-fadeUp inline-flex items-center gap-2 rounded-full border border-ink-600 bg-ink-900/70 px-3 py-1 text-xs text-slate-300 backdrop-blur">
            <span className="relative flex h-2 w-2"><span className="absolute inset-0 rounded-full bg-pass animate-pulseRing" /><span className="relative h-2 w-2 rounded-full bg-pass" /></span>
            <Sparkles size={13} className="text-signal" />Computer vision for Industry 4.0
          </div>
          <h1 className="mt-6 animate-fadeUp text-4xl font-semibold leading-[1.08] [animation-delay:80ms] sm:text-5xl xl:text-[3.5rem]">
            Find every defect<br className="hidden sm:block" /> <span className="text-gradient">before it ships.</span>
          </h1>
          <p className="mt-6 max-w-xl animate-fadeUp text-lg leading-relaxed text-slate-400 [animation-delay:160ms]">
            VisionInspect AI checks product images automatically. It finds and classifies defects, scores how severe they are, and makes a pass/fail call, so quality teams spend less time on manual inspection and catch more problems.
          </p>
          <div className="mt-8 flex animate-fadeUp flex-wrap gap-3 [animation-delay:240ms]">
            <Link to={cta.to} className="ring-gradient btn-primary rounded-xl px-5 py-3 text-base">{user ? 'Open console' : 'Get started'}<ArrowRight size={17} className="transition-transform group-hover:translate-x-1" /></Link>
            <a href="#severity" className="btn-ghost px-5 py-3 text-base"><MousePointerClick size={17} />Try the severity model</a>
          </div>
          <dl className="mt-12 grid max-w-lg animate-fadeUp grid-cols-3 gap-6 border-t border-ink-700 pt-6 [animation-delay:320ms]">
            {[[15, 'product categories'], [5354, 'labelled images'], [73, 'defect types']].map(([v, k]) => <HeroStat key={k} value={v} label={k} />)}
          </dl>
        </div>
        <div className="animate-fadeUp [animation-delay:200ms]">
          <div className="inspection-path panel-pad relative overflow-hidden border-signal/20 bg-signal/5">
            <div className="absolute -right-16 -top-16 h-48 w-48 rounded-full bg-signal/10 blur-3xl" />
            <div className="relative z-10 flex items-center gap-3 text-signal"><ScanLine size={22} /><span className="font-mono text-xs uppercase tracking-[.2em]">Measured inspection path</span></div>
            <div className="relative mt-6 space-y-4">
              {[['01', 'Upload a product image'], ['02', 'Run the trained detector'], ['03', 'Review visible evidence'], ['04', 'Record the quality decision']].map(([n, label], i) => (
                <div key={n} className="inspection-step relative z-10 flex items-center gap-3 border-b border-ink-700/70 pb-3 last:border-0 last:pb-0" style={{ '--step-delay': `${i * 0.8}s` }}>
                  <span className="font-mono text-xs text-signal">{n}</span><span className="text-sm text-slate-200">{label}</span>
                </div>
              ))}
            </div>
            <p className="relative z-10 mt-6 text-xs leading-relaxed text-slate-500">Results shown in the console come from uploaded images or the labelled MVTec AD benchmark. No pre-filled production history is used.</p>
            <div className="relative z-10 mt-5 flex items-center justify-between gap-3 rounded-xl border border-signal/20 bg-ink-950/20 px-3.5 py-3">
              <div>
                <div className="font-mono text-[10px] uppercase tracking-[.18em] text-signal">Inspection signal</div>
                <div className="mt-1 text-xs text-slate-400">Heatmap · regions · decision</div>
              </div>
              <div className="flex items-center gap-2 rounded-full bg-pass/10 px-2.5 py-1 text-[10px] font-medium uppercase tracking-wider text-pass ring-1 ring-pass/25">
                <span className="relative flex h-2 w-2"><span className="absolute inset-0 rounded-full bg-pass animate-pulseRing" /><span className="relative h-2 w-2 rounded-full bg-pass" /></span>
                Model ready
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* product marquee */}
      <div className="relative border-y border-ink-700 bg-ink-900/40 py-4 [mask-image:linear-gradient(90deg,transparent,black_12%,black_88%,transparent)]" aria-label="Product categories">
        <div className="flex w-max animate-marquee gap-3 hover:[animation-play-state:paused]">
          {[...CATEGORIES, ...CATEGORIES].map((c, i) => (
            <span key={i} className="rounded-lg border border-ink-600 bg-ink-850 px-3 py-1.5 font-mono text-xs text-slate-400">{c}</span>
          ))}
        </div>
      </div>

      {/* workflow */}
      <section id="workflow" className="relative py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <SectionTitle eyebrow="Workflow" title="From the camera to a decision in milliseconds" />
          <ol className="relative mt-12 grid gap-4 md:grid-cols-4">
            <div className="pointer-events-none absolute left-[12%] right-[12%] top-[44px] hidden h-px bg-gradient-to-r from-transparent via-signal/40 to-transparent md:block" aria-hidden="true" />
            {STEPS.map(({ icon: Icon, title, desc }, i) => (
              <li key={title} className="reveal panel-pad spotlight group relative transition-all duration-300 hover:-translate-y-1 hover:shadow-lift" style={{ '--d': `${i * 90}ms` }}>
                <div className="flex items-center justify-between">
                  <div className="rounded-xl bg-signal/10 p-2.5 text-signal ring-1 ring-signal/20 transition-all duration-300 group-hover:scale-110 group-hover:shadow-glow"><Icon size={20} /></div>
                  <span className="font-mono text-xs text-slate-500">0{i + 1}</span>
                </div>
                <div className="mt-5 font-medium text-slate-100">{title}</div>
                <p className="mt-1.5 text-sm text-slate-400 leading-relaxed">{desc}</p>
              </li>
            ))}
          </ol>
        </div>
      </section>

      {/* results */}
      <section id="results" className="border-y border-ink-700 bg-ink-900/40 py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <SectionTitle eyebrow="Validated results" title="Measured on 1,725 MVTec AD test images" desc="Every number below comes from the validation script. None of them are targets." />
          <div className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {RESULTS.map((r, i) => <ResultCard key={r.label} {...r} delay={i * 90} />)}
          </div>
        </div>
      </section>

      {/* modules */}
      <section id="platform" className="mx-auto max-w-6xl px-4 py-24 sm:px-6">
        <SectionTitle eyebrow="Platform" title="Seven modules, one inspection platform" desc="Each module covers one stage of quality inspection, and all seven are live." />
        <div className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {MODULES.map(({ icon: Icon, title, desc }, i) => (
            <div key={title} className="reveal panel-pad spotlight group transition-all duration-300 hover:-translate-y-1 hover:shadow-lift" style={{ '--d': `${(i % 3) * 90}ms` }}>
              <div className="flex items-start justify-between">
                <div className="rounded-xl bg-ink-800 p-2.5 ring-1 ring-ink-600 transition-all duration-300 group-hover:bg-signal/10 group-hover:ring-signal/30 group-hover:-rotate-6">
                  <Icon size={20} className="text-slate-300 transition-colors group-hover:text-signal" strokeWidth={1.8} />
                </div>
                <span className="chip bg-pass/10 text-pass ring-pass/25"><span className="h-1.5 w-1.5 rounded-full bg-pass" />live</span>
              </div>
              <div className="mt-5 font-medium text-slate-100">{title}</div>
              <p className="mt-1.5 text-sm text-slate-400 leading-relaxed">{desc}</p>
            </div>
          ))}
        </div>
      </section>

      {/* severity — interactive */}
      <section id="severity" className="border-y border-ink-700 bg-ink-900/40 py-24">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <SectionTitle eyebrow="Severity model · try it" title="A severity score you can check"
            desc="Drag the sliders. This is the exact weighting the platform uses to decide each part, and it starts on the project brief's own worked example." />
          <div className="reveal mt-12"><SeverityPlayground /></div>
        </div>
      </section>

      {/* dataset */}
      <section id="dataset" className="mx-auto max-w-6xl px-4 py-24 sm:px-6">
        <div className="reveal panel spotlight relative overflow-hidden p-8 sm:p-12">
          <div className="pointer-events-none absolute -right-20 -top-20 h-72 w-72 rounded-full bg-indigo-500/15 blur-3xl animate-drift" />
          <div className="relative grid gap-10 lg:grid-cols-[1.2fr_1fr] items-center">
            <div>
              <div className="inline-flex items-center gap-2 text-xs font-mono uppercase tracking-[.2em] text-signal"><Database size={14} />Benchmark data</div>
              <h2 className="mt-3 text-3xl font-semibold">Trained and tested on MVTec AD</h2>
              <p className="mt-4 text-slate-400 leading-relaxed">
                MVTec AD is the industry-standard benchmark for anomaly detection. It covers 15 kinds of objects and textures, from bottles and screws to carpet and leather, and marks every defect at the pixel level.
              </p>
            </div>
            <div className="flex flex-wrap gap-2">
              {CATEGORIES.map((c, i) => (
                <span key={c} className="reveal rounded-lg border border-ink-600 bg-ink-850 px-3 py-1.5 font-mono text-xs text-slate-300 transition hover:-translate-y-0.5 hover:border-signal/50 hover:text-signal" style={{ '--d': `${i * 30}ms` }}>{c}</span>
              ))}
            </div>
          </div>
        </div>
      </section>

      {/* cta */}
      <section className="reveal relative mx-auto max-w-6xl px-4 pb-24 text-center sm:px-6">
        <h2 className="text-3xl font-semibold sm:text-4xl">Ready to <span className="text-gradient">inspect?</span></h2>
        <p className="mt-3 text-slate-400">Sign in to upload images, inspect labelled benchmark samples, and review measured quality results.</p>
        <Link to={cta.to} className="ring-gradient btn-primary mt-8 rounded-xl px-6 py-3 text-base">{cta.label}<ArrowRight size={17} /></Link>
        <p className="mt-6 text-xs text-slate-500">Tip: press <span className="kbd">T</span> to switch theme, or <span className="kbd">?</span> for shortcuts.</p>
      </section>

      <footer className="border-t border-ink-700 py-8">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 text-xs text-slate-500 sm:px-6">
          <Logo size={22} />
          <span>Infosys Springboard internship project · MVTec AD dataset © MVTec Software GmbH, CC BY-NC-SA 4.0</span>
        </div>
      </footer>
    </div>
  )
}

function HeroStat({ value, label }) {
  const [ref, v] = useCountOnView(value, 1200)
  return <div ref={ref}><dt className="text-2xl font-semibold text-slate-50 tabular-nums">{Math.round(v).toLocaleString()}</dt><dd className="mt-1 text-xs text-slate-500">{label}</dd></div>
}

function ResultCard({ value, suffix, decimals, label, delay }) {
  const [ref, v] = useCountOnView(value, 1600)
  return (
    <div ref={ref} className="reveal panel-pad spotlight group text-center transition-all duration-300 hover:-translate-y-1 hover:shadow-lift" style={{ '--d': `${delay}ms` }}>
      <div className="font-semibold tabular-nums text-4xl sm:text-5xl"><span className="text-gradient">{v.toFixed(decimals)}{suffix}</span></div>
      <div className="mt-2 text-sm text-slate-400">{label}</div>
    </div>
  )
}

/** Interactive version of the brief's severity framework (same weights and levels as services/severity.py). */
function SeverityPlayground() {
  const [s, setS] = useState({ size: 85, location: 90, type: 95, confidence: 92 }) // brief's worked example
  const W = { size: 0.3, location: 0.25, type: 0.25, confidence: 0.2 }
  const score = Object.keys(W).reduce((t, k) => t + W[k] * s[k], 0)
  const level = score >= 80 ? ['Critical', 'REJECT', 'text-fail', 'bg-fail', 'Reject the product and trigger the quality inspection workflow']
    : score >= 60 ? ['High', 'REWORK', 'text-orange-300', 'bg-orange-400', 'Repair or rework recommended']
      : score >= 40 ? ['Medium', 'REVIEW', 'text-warn', 'bg-warn', 'Hold for inspection review']
        : ['Low', 'ACCEPT', 'text-pass', 'bg-pass', 'Minor cosmetic defect, generally acceptable']
  const review = s.confidence < 70
  const decision = review ? 'REVIEW' : level[1]
  const presets = [['Brief example', { size: 85, location: 90, type: 95, confidence: 92 }], ['Light scratch', { size: 18, location: 40, type: 45, confidence: 88 }],
    ['Unsure model', { size: 55, location: 60, type: 70, confidence: 52 }], ['Missing part', { size: 70, location: 95, type: 100, confidence: 96 }]]
  return (
    <div className="grid gap-6 lg:grid-cols-[1.2fr_1fr]">
      <div className="panel-pad space-y-5">
        <div className="flex flex-wrap gap-2">
          {presets.map(([l, v]) => (
            <button key={l} onClick={() => setS(v)} className="rounded-lg border border-ink-600 px-3 py-1.5 text-xs text-slate-300 transition hover:border-signal/50 hover:text-signal active:scale-95">{l}</button>
          ))}
        </div>
        {[['size', 'Defect size', 30], ['location', 'Location criticality', 25], ['type', 'Defect type seriousness', 25], ['confidence', 'Model confidence', 20]].map(([k, l, w]) => (
          <div key={k}>
            <div className="flex justify-between text-sm"><span className="text-slate-300">{l} <span className="text-slate-500">× {w}%</span></span><span className="font-mono text-slate-100 tabular-nums">{s[k]}</span></div>
            <input type="range" min="0" max="100" value={s[k]} onChange={(e) => setS({ ...s, [k]: +e.target.value })}
              className="mt-2 w-full accent-cyan-500" aria-label={l} />
          </div>
        ))}
        <div className="rounded-xl border border-ink-700 bg-ink-850 p-3 font-mono text-xs text-slate-400">
          0.30·{s.size} + 0.25·{s.location} + 0.25·{s.type} + 0.20·{s.confidence} = <span className="text-slate-100">{score.toFixed(2)}</span>
        </div>
      </div>
      <div className="panel-pad flex flex-col items-center justify-center text-center">
        <div className="relative grid h-48 w-48 place-items-center">
          <svg viewBox="0 0 120 120" className="absolute inset-0 -rotate-90" aria-hidden="true">
            <circle cx="60" cy="60" r="52" fill="none" strokeWidth="10" style={{ stroke: 'rgb(var(--ink-700))' }} />
            <circle cx="60" cy="60" r="52" fill="none" strokeWidth="10" strokeLinecap="round" className={`${level[2]} transition-all duration-500`}
              style={{ stroke: 'currentColor', strokeDasharray: `${(score / 100) * 326.7} 326.7` }} />
          </svg>
          <div>
            <div className="text-5xl font-semibold tabular-nums text-slate-50">{score.toFixed(1)}</div>
            <div className={`mt-1 text-sm font-semibold ${level[2]}`}>{level[0]}</div>
          </div>
        </div>
        <div key={decision} className={`mt-5 animate-popIn rounded-xl px-4 py-2 font-mono text-lg font-bold tracking-wider text-white ${review ? 'bg-sky-500' : level[3]}`}>{decision}</div>
        <p className="mt-3 max-w-xs text-sm text-slate-400">{review ? 'Confidence is below 70, so a person makes the final call in the review queue.' : level[4]}</p>
        <div className="mt-4 flex items-center gap-2 text-xs text-slate-500"><CheckCircle2 size={14} className="text-signal" />The brief prints 88 for its example; the formula gives 90.15 (Critical either way).</div>
      </div>
    </div>
  )
}

function SectionTitle({ eyebrow, title, desc, align = 'center' }) {
  return (
    <div className={`reveal ${align === 'center' ? 'mx-auto max-w-2xl text-center' : ''}`}>
      <div className="text-xs font-mono uppercase tracking-[.2em] text-signal">{eyebrow}</div>
      <h2 className="mt-3 text-3xl font-semibold sm:text-4xl">{title}</h2>
      {desc && <p className="mt-4 text-slate-400 leading-relaxed">{desc}</p>}
    </div>
  )
}
