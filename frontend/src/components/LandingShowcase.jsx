import { useEffect, useMemo, useState } from 'react'
import {
  Activity, ArrowDown, ArrowRight, BarChart3, Boxes, BrainCircuit, Check, CheckCircle2, ChevronDown,
  CircleDot, Database, FileBarChart, Gauge, GitBranch, Image, Info, Layers3, Play, RotateCcw, ScanSearch,
  ShieldCheck, Sparkles, Square, Workflow, X,
} from 'lucide-react'
import { CATEGORY_RESULTS, HEADLINE_RESULTS, SHOWCASE_EXAMPLES } from '../landingEvidence.js'
import ArchitectureExplorer from './ArchitectureExplorer.jsx'

const ARCHITECTURE = {
  training: [
    { id: 'train-data', icon: Database, title: 'MVTec AD', tech: '15 products · train/good', body: 'The official benchmark is scanned from the configured MVTec root. Training uses defect-free train images; test labels are reserved for evaluation and classifier cross-validation.', input: 'Extracted MVTec folders', output: 'Good-image paths + test labels', why: 'Normal-only training matches the industrial setting where defective examples are scarce.' },
    { id: 'features', icon: BrainCircuit, title: 'ResNet-18 features', tech: 'ImageNet trunk · layer2 + layer3', body: 'Each image is resized to 224 px, normalized with ImageNet statistics, and converted into locally-aware 384-dimensional patch descriptors.', input: 'Good product images', output: 'Spatial patch descriptors', why: 'Mid-level CNN features capture texture and local context without training a detector from scratch.' },
    { id: 'memory', icon: Boxes, title: 'PatchCore memory bank', tech: 'Greedy k-center coreset', body: 'Good-image patches are pooled, reduced with a greedy coreset, and stored as the normal reference for one product category.', input: 'Normal patch descriptors', output: 'Category model.pt memory bank', why: 'The coreset keeps inference memory and CPU cost bounded while preserving normal variation.' },
    { id: 'calibration', icon: Gauge, title: 'Threshold calibration', tech: 'Held-out good images · 3σ', body: 'A held-out portion of good images calibrates the image threshold and the 99.9th-percentile pixel threshold without using defect labels.', input: 'Held-out normal scores/maps', output: 'Image + pixel thresholds', why: 'This makes the defect decision measurable and keeps the calibration honest.' },
    { id: 'classifier-train', icon: GitBranch, title: 'Defect classifier', tech: 'Softmax · stratified 5-fold CV', body: 'For labelled defective test images, the detector features feed a category-specific classifier. Metrics are cross-validated, then the final classifier is fitted for inference.', input: 'Defective test labels + features', output: 'classifier.pt + classifier_metrics.json', why: 'It adds a named defect type after the category-level anomaly detector flags a part.' },
    { id: 'evidence', icon: FileBarChart, title: 'Metrics evidence', tech: 'JSON reports · validation.py', body: 'The training and validation scripts write category metrics, classifier metrics, pooled validation results, benchmark timings, and model summaries.', input: 'Predictions + MVTec masks', output: 'metrics.json · validation.json', why: 'The landing-page results are sourced from these committed Python-generated artifacts.' },
  ],
  inference: [
    { id: 'input', icon: Image, title: 'Image input', tech: 'Upload · MVTec import · camera sim', body: 'A product image enters through the upload route, MVTec importer, or clearly-labelled benchmark camera simulator.', input: 'PNG / JPG / BMP / TIFF', output: 'Pending InspectionImage row', why: 'All input paths share the same validation and ingest service.' },
    { id: 'ingest', icon: ShieldCheck, title: 'Validate + ingest', tech: 'OpenCV · SHA-256 · SQLAlchemy', body: 'The file is decoded, hashed, checked for type, size, resolution, blankness, sharpness, and exposure, then stored with its batch metadata.', input: 'Raw image bytes', output: 'Validated image + quality features', why: 'Bad or duplicate inputs are rejected before they reach the model.' },
    { id: 'detect', icon: BrainCircuit, title: 'PatchCore detector', tech: 'ResNet-18 · nearest memory patch', body: 'The category model compares every image patch with the normal memory bank. The largest distance becomes the image anomaly score and the distance map becomes the localization evidence.', input: 'Validated category image', output: 'Score + anomaly map', why: 'This is the actual production detector in app/ml/patchcore.py.' },
    { id: 'localize', icon: ScanSearch, title: 'Heatmap + regions', tech: 'Pixel threshold · connected components', body: 'The smoothed anomaly map is thresholded, morphologically opened, and converted into relative region boxes. A transparent heatmap PNG is saved for the viewer.', input: 'Anomaly map + pixel threshold', output: 'Heatmap + detected regions', why: 'The evaluator can see why a part was flagged instead of receiving only a label.' },
    { id: 'classify', icon: TagsIcon, title: 'Defect type', tech: 'Softmax top-k classifier', body: 'The classifier reuses the detector features for a flagged image and returns the leading defect type, probability, and top alternatives.', input: 'Detector features + regions', output: 'Type + probability + top-k', why: 'Feature reuse is part of the measured Milestone 4 speed optimization.' },
    { id: 'severity', icon: Gauge, title: 'Severity assessment', tech: '30 / 25 / 25 / 20 weighted score', body: 'Size, location, type seriousness, and confidence produce an explainable 0–100 severity score. Confidence below 70 routes the part to review.', input: 'Regions + type + confidence', output: 'Severity level + review flag', why: 'The quality decision is auditable instead of being a hidden model output.' },
    { id: 'decision', icon: CheckCircle2, title: 'Quality decision', tech: 'PASS · ACCEPT · REVIEW · REWORK · REJECT', body: 'The quality service maps severity and confidence to a proposed decision, stores the assessment, and allows a reviewer to resolve uncertain cases.', input: 'Severity assessment', output: 'Decision + review record', why: 'Human review remains part of the safety workflow for uncertain predictions.' },
    { id: 'frontend', icon: Workflow, title: 'React console', tech: 'REST /api · JWT bearer', body: 'The frontend requests batches, model metrics, heatmaps, reports, analytics, and review actions from FastAPI and renders the result for the operator.', input: 'API records + image files', output: 'Viewer · report · analytics', why: 'The public landing page explains the system; protected console pages handle user-specific inspection data.' },
  ],
}

function TagsIcon(props) { return <span className="grid h-5 w-5 place-items-center rounded border border-current text-[9px] font-bold" {...props}>T</span> }

function ArchitectureNode({ node, active, connected, onSelect }) {
  const Icon = node.icon
  return (
    <button type="button" onClick={() => onSelect(node.id)} className={`architecture-node group text-left ${active ? 'is-active' : ''} ${connected ? 'is-connected' : ''}`}>
      <span className="architecture-node-icon"><Icon size={16} /></span>
      <span className="min-w-0 flex-1"><span className="block truncate text-sm font-medium text-slate-100">{node.title}</span><span className="mt-1 block truncate font-mono text-[10px] uppercase tracking-wider text-signal">{node.tech}</span></span>
      <ArrowRight size={14} className="architecture-node-arrow shrink-0 text-slate-600 transition group-hover:text-signal" />
    </button>
  )
}

function FlowLane({ label, nodes, activeId, setActiveId }) {
  return (
    <div className="relative z-10">
      <div className="mb-3 flex items-center gap-2 text-[10px] font-mono uppercase tracking-[.2em] text-slate-500"><span className="h-px flex-1 bg-ink-700" />{label}<span className="h-px flex-1 bg-ink-700" /></div>
      <div className="architecture-lane">
        {nodes.map((node, i) => <div key={node.id} className="flex min-w-0 flex-1 items-center gap-2"><ArchitectureNode node={node} active={node.id === activeId} connected={node.id === activeId || (i > 0 && nodes[i - 1].id === activeId) || (i < nodes.length - 1 && nodes[i + 1].id === activeId)} onSelect={setActiveId} />{i < nodes.length - 1 && <span className="architecture-arrow"><ArrowRight size={14} /></span>}</div>)}
      </div>
    </div>
  )
}

export function ArchitectureSection() {
  const [mode, setMode] = useState('complete')
  const [activeId, setActiveId] = useState('detect')
  const [playing, setPlaying] = useState(false)
  const nodes = mode === 'training' ? ARCHITECTURE.training : ARCHITECTURE.inference
  const active = [...ARCHITECTURE.training, ...ARCHITECTURE.inference].find((n) => n.id === activeId) || nodes[0]
  const ActiveIcon = active.icon

  useEffect(() => {
    if (!playing) return undefined
    const timer = setInterval(() => {
      setActiveId((current) => {
        const list = mode === 'training' ? ARCHITECTURE.training : ARCHITECTURE.inference
        const index = list.findIndex((n) => n.id === current)
        return list[(index + 1) % list.length].id
      })
    }, 1600)
    return () => clearInterval(timer)
  }, [mode, playing])

  const setView = (next) => { setMode(next); setPlaying(false); setActiveId((next === 'training' ? ARCHITECTURE.training : ARCHITECTURE.inference)[0].id) }
  return (
    <section id="architecture" className="border-y border-ink-700 bg-ink-900/30 py-24">
      <div className="mx-auto max-w-7xl px-4 sm:px-6">
        <ShowcaseHeading eyebrow="System map" title="Behind the Intelligence" desc="Explore the architecture powering intelligent industrial quality inspection." />
        <div className="mt-12 grid gap-5 xl:grid-cols-[1fr_310px]">
          <div className="panel-pad overflow-hidden">
            <div className="mb-6 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap gap-2">
                {[['complete', 'Complete architecture'], ['training', 'Training pipeline'], ['inference', 'Inference pipeline']].map(([value, label]) => <button key={value} type="button" onClick={() => setView(value)} className={`rounded-lg px-3 py-1.5 text-xs transition ${mode === value ? 'bg-signal text-ink-950' : 'border border-ink-600 text-slate-400 hover:border-signal/50 hover:text-signal'}`}>{label}</button>)}
              </div>
              <button type="button" onClick={() => setPlaying((v) => !v)} className="btn-ghost py-1.5 text-xs">{playing ? <Square size={13} /> : <Play size={13} />}{playing ? 'Pause workflow' : 'Play workflow'}</button>
            </div>
            {mode === 'complete' ? <div className="space-y-7"><FlowLane label="Training and evaluation" nodes={ARCHITECTURE.training} activeId={activeId} setActiveId={setActiveId} /><div className="flex justify-center text-signal/60"><ArrowDown size={18} className="animate-bounce" /></div><FlowLane label="Runtime inference and quality decision" nodes={ARCHITECTURE.inference} activeId={activeId} setActiveId={setActiveId} /></div> : <FlowLane label={mode === 'training' ? 'Training and evaluation' : 'Runtime inference and quality decision'} nodes={nodes} activeId={activeId} setActiveId={setActiveId} />}
            <div className="mt-7 flex items-center gap-2 border-t border-ink-700 pt-4 text-[11px] text-slate-500"><CircleDot size={13} className="text-signal" /> Click any node for inputs, outputs, technique, and its role in the system.</div>
          </div>
          <div className="panel-pad min-h-[270px] border-signal/20 bg-signal/5">
            <div className="flex items-center justify-between text-[10px] font-mono uppercase tracking-[.2em] text-signal"><span>Component dossier</span><Info size={14} /></div>
            <div className="mt-5 flex items-start gap-3"><span className="rounded-xl bg-signal/10 p-2.5 text-signal ring-1 ring-signal/20"><ActiveIcon size={18} /></span><div><h3 className="text-lg font-semibold text-slate-50">{active.title}</h3><p className="mt-1 font-mono text-[10px] uppercase tracking-wider text-signal">{active.tech}</p></div></div>
            <p className="mt-5 text-sm leading-relaxed text-slate-400">{active.body}</p>
            <dl className="mt-5 space-y-3 text-xs"><div className="flex gap-3"><dt className="w-16 shrink-0 text-slate-500">Input</dt><dd className="text-slate-200">{active.input}</dd></div><div className="flex gap-3"><dt className="w-16 shrink-0 text-slate-500">Output</dt><dd className="text-slate-200">{active.output}</dd></div></dl>
            <div className="mt-5 rounded-lg border border-ink-600 bg-ink-950/30 p-3 text-xs leading-relaxed text-slate-400"><span className="text-signal">Why it matters · </span>{active.why}</div>
          </div>
        </div>
      </div>
    </section>
  )
}

function ShowcaseHeading({ eyebrow, title, desc }) {
  return <div className="reveal mx-auto max-w-2xl text-center"><div className="text-xs font-mono uppercase tracking-[.2em] text-signal">{eyebrow}</div><h2 className="mt-3 text-3xl font-semibold sm:text-4xl">{title}</h2><p className="mt-4 text-slate-400 leading-relaxed">{desc}</p></div>
}

export function PerformanceSection() {
  const [metric, setMetric] = useState('ap')
  const [selected, setSelected] = useState('bottle')
  const [expanded, setExpanded] = useState(false)
  const selectedRow = CATEGORY_RESULTS.find((r) => r.category === selected)
  const metricLabels = { ap: 'Average precision', f1: 'Detection F1', recall: 'Detection recall', classifier: 'Type CV accuracy' }
  const rows = useMemo(() => expanded ? CATEGORY_RESULTS : CATEGORY_RESULTS.slice(0, 8), [expanded])
  return (
    <section id="results" className="border-y border-ink-700 bg-ink-900/40 py-24">
      <div className="mx-auto max-w-7xl px-4 sm:px-6">
        <ShowcaseHeading eyebrow="Verified evidence" title="Performance, Proven by Data" desc="Evaluating inspection intelligence through measurable experimental results." />
        <div className="mt-12 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">{HEADLINE_RESULTS.map(([value, label, note]) => <div key={label} className="panel-pad spotlight"><div className="text-gradient text-4xl font-semibold tabular-nums">{value}</div><div className="mt-2 text-sm font-medium text-slate-200">{label}</div><div className="mt-1 text-[11px] leading-relaxed text-slate-500">{note}</div></div>)}</div>
        <div className="mt-6 grid gap-5 lg:grid-cols-[1.1fr_.9fr]">
          <div className="panel-pad"><div className="flex flex-wrap items-center justify-between gap-3"><div><div className="text-sm font-medium text-slate-100">Category comparison</div><div className="mt-1 text-xs text-slate-500">Full MVTec AD test split · select a metric</div></div><div className="flex flex-wrap gap-1.5">{Object.entries(metricLabels).map(([key, label]) => <button key={key} type="button" title={label} onClick={() => setMetric(key)} className={`rounded-md px-2.5 py-1 text-[11px] ${metric === key ? 'bg-signal/15 text-signal ring-1 ring-signal/30' : 'text-slate-500 hover:text-slate-200'}`}>{label}</button>)}</div></div><div className="mt-6 space-y-2.5">{rows.map((row) => { const value = row[metric] ?? 0; return <button key={row.category} type="button" onClick={() => setSelected(row.category)} className={`group flex w-full items-center gap-3 rounded-lg px-2 py-1.5 text-left transition ${selected === row.category ? 'bg-signal/10' : 'hover:bg-ink-800'}`}><span className="w-20 shrink-0 font-mono text-xs text-slate-400">{row.category}</span><span className="h-2 flex-1 overflow-hidden rounded-full bg-ink-700"><span className={`block h-full rounded-full transition-all duration-700 ${selected === row.category ? 'bg-signal' : 'bg-slate-500 group-hover:bg-signal/70'}`} style={{ width: `${value * 100}%` }} /></span><span className="w-12 text-right font-mono text-xs text-slate-200">{value === 0 ? 'n/a' : `${(value * 100).toFixed(1)}%`}</span></button> })}</div><button type="button" onClick={() => setExpanded((v) => !v)} className="mt-5 flex items-center gap-2 text-xs text-signal hover:text-signal-soft">{expanded ? 'Show fewer categories' : 'Show all 15 categories'}<ChevronDown size={14} className={expanded ? 'rotate-180' : ''} /></button></div>
          <div className="panel-pad border-signal/20 bg-signal/5"><div className="flex items-center justify-between"><div><div className="text-[10px] font-mono uppercase tracking-[.2em] text-signal">Selected category</div><h3 className="mt-2 text-2xl font-semibold capitalize text-slate-50">{selectedRow.category}</h3></div><BarChart3 className="text-signal" size={20} /></div><div className="mt-6 grid grid-cols-2 gap-2">{[['AP', selectedRow.ap], ['Precision', selectedRow.precision], ['Recall', selectedRow.recall], ['F1', selectedRow.f1], ['Localization hit', selectedRow.localization], ['Type CV', selectedRow.classifier]].map(([label, value]) => <div key={label} className="rounded-lg border border-ink-600 bg-ink-950/20 p-3"><div className="text-[10px] uppercase tracking-wider text-slate-500">{label}</div><div className="mt-1 font-mono text-lg text-slate-100">{value == null ? 'n/a' : `${(value * 100).toFixed(1)}%`}</div></div>)}</div><p className="mt-5 text-xs leading-relaxed text-slate-500">AP, precision, recall and F1 come from the category detector evaluation. Localization hit is the share of defective test images touched by a predicted region. Type CV is the classifier's stratified five-fold cross-validation accuracy.</p></div>
        </div>
        <div className="mt-5 grid gap-3 md:grid-cols-4">{[['84.3%', 'pooled detection accuracy'], ['3.2%', 'false defect rate'], ['82.0%', 'localization hit rate'], ['86.6%', 'inspection automation rate']].map(([v, l]) => <div key={l} className="flex items-center gap-3 rounded-xl border border-ink-700 bg-ink-900/50 px-4 py-3"><CheckCircle2 size={16} className="text-pass" /><div><div className="font-mono text-lg text-slate-100">{v}</div><div className="text-[11px] text-slate-500">{l}</div></div></div>)}</div>
        <p className="mt-6 text-center text-[11px] text-slate-500">Source: <code>backend/scripts/validate.py</code>, <code>backend/models/validation.json</code>, category metrics, and <code>docs/PERFORMANCE.md</code>. Test results are not training accuracy.</p>
      </div>
    </section>
  )
}

function PreviewImage({ src, alt, className = '' }) { return <img src={src} alt={alt} className={`h-full w-full object-contain ${className}`} /> }

export function BenchmarkPreview() {
  const example = SHOWCASE_EXAMPLES[0]
  const [stage, setStage] = useState(0)
  useEffect(() => { const t = setInterval(() => setStage((s) => (s + 1) % 5), 2600); return () => clearInterval(t) }, [])
  const image = stage >= 3 ? example.regions : stage >= 2 ? example.heatmap : example.original
  const labels = ['benchmark image', 'feature scan', 'anomaly evidence', 'localized region', 'quality decision']
  return <div className="benchmark-preview panel-pad relative overflow-hidden border-signal/20 bg-signal/5"><div className="absolute -right-12 -top-12 h-40 w-40 rounded-full bg-signal/15 blur-3xl animate-drift" /><div className="relative z-10 flex items-center justify-between"><div><div className="flex items-center gap-2 text-[10px] font-mono uppercase tracking-[.2em] text-signal"><Sparkles size={13} />Benchmark inspection preview</div><div className="mt-1 text-[11px] text-slate-500">MVTec AD · bottle / broken_large · PatchCore-r18-v1</div></div><span className="rounded-full bg-signal/10 px-2 py-1 text-[10px] font-mono text-signal">{labels[stage]}</span></div><div className="benchmark-stage relative z-10 mt-5 aspect-[4/3] overflow-hidden rounded-xl border border-ink-600 bg-ink-950"><PreviewImage src={image} alt={`Verified ${labels[stage]} for bottle broken_large`} /><div className={`benchmark-scan ${stage === 1 ? 'is-visible' : ''}`} /><div className="absolute inset-x-3 bottom-3 flex items-center justify-between rounded-lg bg-ink-950/75 px-3 py-2 text-[10px] font-mono backdrop-blur"><span className="text-slate-400">{stage >= 4 ? 'severity 86.9 · confidence 99.9' : 'verified MVTec test sample'}</span><span className={stage >= 4 ? 'text-fail' : 'text-signal'}>{stage >= 4 ? 'REJECT' : 'PROCESSING'}</span></div></div><div className="relative z-10 mt-4 flex items-center gap-1.5">{labels.map((label, i) => <button key={label} type="button" aria-label={label} onClick={() => setStage(i)} className={`h-1.5 flex-1 rounded-full transition ${i <= stage ? 'bg-signal' : 'bg-ink-600'}`} />)}</div><div className="relative z-10 mt-4 grid grid-cols-3 gap-2 text-center text-[10px]"><div className="rounded-lg bg-ink-950/30 p-2"><div className="text-slate-500">ANOMALY</div><div className="mt-1 font-mono text-slate-100">91.2</div></div><div className="rounded-lg bg-ink-950/30 p-2"><div className="text-slate-500">TYPE</div><div className="mt-1 font-mono text-slate-100">broken_large</div></div><div className="rounded-lg bg-ink-950/30 p-2"><div className="text-slate-500">SEVERITY</div><div className="mt-1 font-mono text-fail">critical</div></div></div><div className="relative z-10 mt-4 text-[10px] leading-relaxed text-slate-500">Static benchmark preview generated through the repository's Python inference path; it is not a live authenticated inspection.</div></div>
}

export function GallerySection() {
  const [selected, setSelected] = useState(SHOWCASE_EXAMPLES[0].id)
  const [view, setView] = useState('heatmap')
  const [split, setSplit] = useState(62)
  const example = SHOWCASE_EXAMPLES.find((item) => item.id === selected) || SHOWCASE_EXAMPLES[0]
  const overlay = view === 'ground_truth' && example.groundTruth ? example.groundTruth : view === 'regions' ? example.regions : example.heatmap
  return <section id="action" className="mx-auto max-w-7xl px-4 py-24 sm:px-6"><ShowcaseHeading eyebrow="Verified predictions" title="Intelligence in Action" desc="Actual MVTec examples rendered through the same saved PatchCore and classifier artifacts used by the Python pipeline." /><div className="mt-12 grid gap-5 xl:grid-cols-[1fr_320px]"><div className="panel-pad"><div className="flex flex-wrap gap-2">{SHOWCASE_EXAMPLES.map((item) => <button key={item.id} type="button" onClick={() => { setSelected(item.id); setView('heatmap') }} className={`rounded-lg px-3 py-2 text-left text-xs transition ${item.id === selected ? 'bg-signal text-ink-950' : 'border border-ink-600 text-slate-400 hover:border-signal/50 hover:text-signal'}`}><span className="block font-mono uppercase tracking-wider">{item.category}</span><span className="mt-1 block opacity-75">{item.label}</span></button>)}</div><div className="mt-5 grid gap-5 lg:grid-cols-[1.2fr_.8fr]"><div><div className="comparison-stage relative aspect-[4/3] overflow-hidden rounded-xl border border-ink-600 bg-ink-950"><PreviewImage src={example.original} alt={`${example.category} ${example.label} original`} /><div className="absolute inset-y-0 left-0 overflow-hidden border-r-2 border-signal" style={{ width: `${split}%` }}><PreviewImage src={overlay} alt={`${example.category} ${view} evidence`} className="max-w-none" /></div><span className="absolute left-3 top-3 rounded bg-ink-950/75 px-2 py-1 text-[10px] font-mono text-slate-300">{split}% evidence / original</span><span className="absolute right-3 top-3 rounded bg-ink-950/75 px-2 py-1 text-[10px] font-mono text-slate-300">{view === 'ground_truth' ? 'reference mask' : view}</span></div><input type="range" min="10" max="90" value={split} onChange={(e) => setSplit(Number(e.target.value))} className="mt-4 w-full accent-cyan-400" aria-label="Evidence comparison split" /></div><div className="flex flex-col"><div className="flex flex-wrap gap-1.5">{[['heatmap', 'Model heatmap'], ['regions', 'Model regions'], ...(example.groundTruth ? [['ground_truth', 'Ground truth']] : [])].map(([key, label]) => <button key={key} type="button" onClick={() => setView(key)} className={`rounded-md px-2.5 py-1.5 text-[11px] ${view === key ? 'bg-signal/15 text-signal ring-1 ring-signal/30' : 'border border-ink-600 text-slate-500 hover:text-slate-200'}`}>{label}</button>)}</div><div className={`mt-5 rounded-xl border p-4 ${example.defective ? 'border-fail/30 bg-fail/5' : 'border-pass/30 bg-pass/5'}`}><div className="flex items-center justify-between"><span className="text-[10px] font-mono uppercase tracking-[.18em] text-slate-500">Final decision</span><span className={example.defective ? 'text-fail' : 'text-pass'}>{example.decision}</span></div><div className="mt-4 grid grid-cols-2 gap-3 text-xs"><Metric label="Anomaly score" value={example.score} /><Metric label="Defect type" value={example.defectType} /><Metric label="Severity" value={example.severity} /><Metric label="Confidence" value={`${example.confidence}%`} /></div></div><div className="mt-auto pt-4 text-xs leading-relaxed text-slate-500"><b className="font-medium text-slate-300">What is shown:</b> the original is the MVTec image; heatmap and regions are model outputs generated by PatchCore; the striped reference option is the dataset's ground-truth annotation and is never presented as a prediction.</div></div></div></div><div className="panel-pad border-signal/20 bg-signal/5"><div className="text-[10px] font-mono uppercase tracking-[.2em] text-signal">Evidence record</div><h3 className="mt-3 text-xl font-semibold capitalize text-slate-50">{example.category} · {example.label}</h3><div className="mt-1 text-xs text-slate-500">{example.source}</div><div className="mt-6 space-y-3 text-xs"><div className="flex justify-between gap-3"><span className="text-slate-500">Model version</span><span className="font-mono text-slate-200">patchcore-r18-v1</span></div><div className="flex justify-between gap-3"><span className="text-slate-500">Type probability</span><span className="font-mono text-slate-200">{example.typeProbability ? `${example.typeProbability}%` : 'n/a'}</span></div><div className="flex justify-between gap-3"><span className="text-slate-500">Severity score</span><span className="font-mono text-slate-200">{example.severityScore}</span></div><div className="flex justify-between gap-3"><span className="text-slate-500">Ground truth</span><span className="font-mono text-slate-200">{example.groundTruth ? 'available' : 'not applicable'}</span></div></div><div className="mt-6 rounded-lg border border-ink-600 bg-ink-950/20 p-3 text-xs leading-relaxed text-slate-400"><span className="text-signal">Interpretation · </span>{example.defective ? 'The anomaly crosses the calibrated image threshold, localized regions are created, and the severity framework proposes rejection.' : 'The anomaly remains below the calibrated threshold, so no defect regions or defect-type classifier result are produced.'}</div></div></div></section>
}

function Metric({ label, value }) { return <div><div className="text-[10px] uppercase tracking-wider text-slate-500">{label}</div><div className="mt-1 font-mono text-slate-100">{value}</div></div> }

export default function LandingShowcase() {
  return <><ArchitectureExplorer /><PerformanceSection /><GallerySection /></>
}
