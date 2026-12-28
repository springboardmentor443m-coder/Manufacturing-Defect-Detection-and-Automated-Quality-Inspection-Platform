import { useEffect, useMemo, useState } from 'react'
import {
  Activity, ArrowDown, ArrowRight, BarChart3, BrainCircuit, CheckCircle2, ChevronLeft, ChevronRight,
  CircleDot, Database, Expand, FileBarChart, Gauge, GitBranch, Image, Info, Layers3, Minimize2,
  Pause, Play, RotateCcw, ScanSearch, ShieldCheck, SlidersHorizontal, Tags, Workflow, X,
} from 'lucide-react'

const N = {
  mvtec: { id: 'mvtec', icon: Database, title: 'MVTec AD dataset', tech: '15 products · train/good + test labels', purpose: 'The configured dataset root is scanned for product categories, defect-free training images, labelled test images, and pixel-level ground-truth masks.', input: 'Extracted MVTec folders', output: 'Good-image paths, test labels, masks', why: 'Normal-only training matches industrial lines where defective examples are rare.' },
  sources: { id: 'sources', icon: Image, title: 'Image sources', tech: 'Upload · MVTec import · camera simulator', purpose: 'Images enter through the upload route, the labelled MVTec importer, or the clearly-marked benchmark camera simulator.', input: 'PNG / JPG / BMP / TIFF', output: 'Raw image bytes + product category', why: 'Every source is routed through the same ingest and validation service.' },
  ingest: { id: 'ingest', icon: ShieldCheck, title: 'Validation + ingest', tech: 'OpenCV · SHA-256 · SQLAlchemy', purpose: 'The file is decoded, hashed, checked for type, size, resolution, blankness, sharpness and exposure, then stored with batch metadata.', input: 'Raw image bytes', output: 'Validated InspectionImage row', why: 'Bad or duplicate inputs are stopped before model inference.' },
  train: { id: 'train', icon: BrainCircuit, title: 'Detector training', tech: 'ResNet-18 feature extractor', purpose: 'The Python training script resizes good images to 224 px and extracts locally-aware features from ResNet-18 layer2 and layer3.', input: 'MVTec train/good images', output: 'Spatial patch descriptors', why: 'Mid-level features capture local texture and surrounding context.' },
  memory: { id: 'memory', icon: Layers3, title: 'PatchCore memory bank', tech: 'Greedy k-center coreset', purpose: 'Normal patch descriptors are reduced to a compact memory bank for each product category.', input: 'Normal patch descriptors', output: 'Category-specific normal representation', why: 'The coreset keeps CPU inference practical while covering normal variation.' },
  calibration: { id: 'calibration', icon: SlidersHorizontal, title: 'Threshold calibration', tech: 'Held-out good images · 3σ + 99.9th percentile', purpose: 'Held-out good images set the image threshold and pixel threshold without using defect labels.', input: 'Held-out normal scores/maps', output: 'Image and pixel thresholds', why: 'The decision boundary is calibrated from normal production appearance.' },
  classifierTrain: { id: 'classifierTrain', icon: Tags, title: 'Defect-type classifier training', tech: 'Softmax · stratified 5-fold CV', purpose: 'Labelled defective test images are described from detector features, cross-validated, and fitted into a category-specific classifier.', input: 'Defective images + labels + features', output: 'classifier.pt + classifier_metrics.json', why: 'It adds a named defect after anomaly detection flags a part.' },
  artifacts: { id: 'artifacts', icon: FileBarChart, title: 'Saved model artifacts', tech: 'model.pt · classifier.pt · metrics.json', purpose: 'The trained memory bank, calibrated thresholds, classifier, and evaluation evidence are persisted per category.', input: 'Trained models + evaluation outputs', output: 'Loadable runtime artifacts', why: 'Runtime inference loads these artifacts; notebooks are not on this execution path.' },
  evaluate: { id: 'evaluate', icon: BarChart3, title: 'Python evaluation', tech: 'validate.py · benchmark.py', purpose: 'The test split is scored for AP, AUROC, precision, recall, F1, localization, classification and latency.', input: 'Predictions + MVTec masks', output: 'validation.json + reports', why: 'The landing-page metrics are sourced from these generated artifacts.' },
  detector: { id: 'detector', icon: BrainCircuit, title: 'PatchCore inference', tech: 'ResNet-18 · nearest normal patch', purpose: 'Every image patch is compared with the category memory bank. The largest distance becomes the anomaly score and the distance map becomes localization evidence.', input: 'Validated category image + model.pt', output: 'Anomaly score + anomaly map', why: 'This is the implemented detector in app/ml/patchcore.py.' },
  localize: { id: 'localize', icon: ScanSearch, title: 'Heatmap + region localization', tech: 'Pixel threshold · morphology · connected components', purpose: 'The smoothed anomaly map is thresholded, morphologically opened, and converted into relative defect-region boxes. A transparent heatmap PNG is saved.', input: 'Anomaly map + pixel threshold', output: 'Heatmap + region boxes', why: 'The operator sees where the model found evidence.' },
  classifier: { id: 'classifier', icon: Tags, title: 'Defect-type prediction', tech: 'Softmax top-k · shared detector features', purpose: 'For a flagged image, the classifier reuses detector features to return the leading defect type, probability, and top alternatives.', input: 'Detector features + flagged image', output: 'Type + probability + top-k', why: 'Feature reuse is part of the measured inference optimization.' },
  severity: { id: 'severity', icon: Gauge, title: 'Severity assessment', tech: 'Size 30% · location 25% · type 25% · confidence 20%', purpose: 'The quality service combines calibrated defect area, product location profile, defect seriousness and confidence into an explainable 0–100 score.', input: 'Regions + type + confidence', output: 'Severity level + review flag', why: 'The decision is auditable instead of being a hidden label.' },
  decision: { id: 'decision', icon: CheckCircle2, title: 'Quality decision', tech: 'PASS · ACCEPT · REVIEW · REWORK · REJECT', purpose: 'Severity and confidence map to a proposed decision. Low-confidence cases are held for human review and the final action is recorded.', input: 'Severity assessment', output: 'Decision + review record', why: 'The system keeps a quality engineer in the loop for uncertain parts.' },
  results: { id: 'results', icon: Workflow, title: 'Frontend results', tech: 'React console · REST /api · JWT', purpose: 'The console renders the original image, heatmap, detected boxes, score, severity, report, review queue and production analytics.', input: 'API records + image files', output: 'Operator evidence and reports', why: 'The public showcase explains the architecture; protected pages hold user-specific history.' },
}

const training = [N.mvtec, N.train, N.memory, N.calibration, N.classifierTrain, N.artifacts, N.evaluate]
const inference = [N.sources, N.ingest, N.detector, N.localize, N.classifier, N.severity, N.decision, N.results]
const completeSequence = ['mvtec', 'train', 'memory', 'calibration', 'artifacts', 'sources', 'ingest', 'detector', 'localize', 'classifier', 'severity', 'decision', 'results']
const trainingSequence = training.map((n) => n.id)
const inferenceSequence = inference.map((n) => n.id)
const allNodes = Object.values(N)

function NodeCard({ node, selected, highlighted, onSelect }) {
  const Icon = node.icon
  return (
    <button type="button" onClick={() => onSelect(node.id)} className={`arch-node ${selected ? 'arch-node-selected' : ''} ${highlighted ? 'arch-node-highlighted' : ''}`} aria-pressed={selected}>
      <span className="arch-node-icon"><Icon size={18} /></span>
      <span className="arch-node-copy">
        <span className="arch-node-title">{node.title}</span>
        <span className="arch-node-tech">{node.tech}</span>
        <span className="arch-node-purpose">{node.purpose}</span>
        <span className="arch-node-io"><b>IN</b> {node.input} <b>→</b> {node.output}</span>
      </span>
      <Info size={14} className="arch-node-info" />
    </button>
  )
}

function Arrow() { return <span className="arch-flow-arrow" aria-hidden="true"><span /><ArrowRight size={16} /></span> }

function Row({ nodes, selectedId, activeId, onSelect }) {
  return <div className="arch-row">{nodes.map((node, i) => <div key={node.id} className="arch-row-item"><NodeCard node={node} selected={node.id === selectedId} highlighted={node.id === activeId} onSelect={onSelect} />{i < nodes.length - 1 && <Arrow />}</div>)}</div>
}

function Group({ eyebrow, title, desc, children, tone = 'cyan' }) {
  return <section className={`arch-group arch-group-${tone}`}><div className="arch-group-heading"><div><div className="arch-group-eyebrow">{eyebrow}</div><h3>{title}</h3><p>{desc}</p></div><span className="arch-group-line" /></div>{children}</section>
}

function Diagram({ mode, selectedId, activeId, onSelect }) {
  if (mode === 'training') return <div className="arch-diagram-space"><Group eyebrow="01 · data foundation" title="Dataset and normal reference" desc="The training scripts consume only defect-free train images for the detector." tone="blue"><Row nodes={[N.mvtec, N.train]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /></Group><div className="arch-vertical-arrow"><ArrowDown size={20} /></div><Group eyebrow="02 · learned representation" title="PatchCore normality model" desc="Local features become a compact normal memory bank and calibrated decision thresholds." tone="violet"><Row nodes={[N.memory, N.calibration]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /></Group><div className="arch-vertical-arrow"><ArrowDown size={20} /></div><Group eyebrow="03 · classification and evidence" title="Defect type and evaluation" desc="The category classifier is trained on labelled defective images; all evidence is written as JSON artifacts." tone="green"><Row nodes={[N.classifierTrain, N.artifacts, N.evaluate]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /></Group></div>
  if (mode === 'inference') return <div className="arch-diagram-space"><Group eyebrow="01 · input" title="Product image enters the system" desc="Upload, MVTec import and camera simulation share the same validation path." tone="blue"><Row nodes={[N.sources, N.ingest]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /></Group><div className="arch-vertical-arrow"><ArrowDown size={20} /></div><Group eyebrow="02 · detection" title="Find and localize anomaly evidence" desc="The saved category model produces both an image decision and a spatial anomaly map." tone="violet"><Row nodes={[N.detector]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /><div className="arch-branch-connector"><ArrowDown size={18} /><span>anomaly score + map</span><ArrowDown size={18} /></div><div className="arch-branch"><NodeCard node={N.localize} selected={selectedId === N.localize.id} highlighted={activeId === N.localize.id} onSelect={onSelect} /><NodeCard node={N.classifier} selected={selectedId === N.classifier.id} highlighted={activeId === N.classifier.id} onSelect={onSelect} /></div></Group><div className="arch-vertical-arrow"><ArrowDown size={20} /></div><Group eyebrow="03 · quality decision" title="Assess, review and communicate" desc="Localization, classification and confidence feed the severity and quality-control rules." tone="green"><Row nodes={[N.severity, N.decision, N.results]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /></Group></div>
  return <div className="arch-diagram-space"><Group eyebrow="01 · shared foundation" title="Dataset, sources and validation" desc="The same MVTec structure supports training evidence and runtime inspection input." tone="blue"><Row nodes={[N.mvtec, N.sources, N.ingest]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /></Group><div className="arch-split-grid"><Group eyebrow="02 · offline preparation" title="Training and evaluation" desc="Python scripts create the models and measured evidence." tone="violet"><Row nodes={[N.train, N.memory]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /><div className="arch-mini-flow"><ArrowDown size={17} /><span>calibrated with held-out good images</span></div><Row nodes={[N.calibration, N.classifierTrain]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /><div className="arch-artifact-pill"><FileBarChart size={14} /><span><b>Runtime handoff</b> model.pt · classifier.pt · thresholds</span></div><Row nodes={[N.artifacts, N.evaluate]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /></Group><Group eyebrow="03 · online path" title="Inference and quality decision" desc="Saved artifacts are loaded when a batch is inspected." tone="green"><Row nodes={[N.detector]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /><div className="arch-mini-flow"><ArrowDown size={17} /><span>one anomaly map branches into two evidence paths</span></div><div className="arch-branch"><NodeCard node={N.localize} selected={selectedId === N.localize.id} highlighted={activeId === N.localize.id} onSelect={onSelect} /><NodeCard node={N.classifier} selected={selectedId === N.classifier.id} highlighted={activeId === N.classifier.id} onSelect={onSelect} /></div><div className="arch-mini-flow"><ArrowDown size={17} /><span>evidence is combined for quality control</span></div><Row nodes={[N.severity, N.decision, N.results]} selectedId={selectedId} activeId={activeId} onSelect={onSelect} /></Group></div></div>
}

export default function ArchitectureExplorer() {
  const [mode, setMode] = useState('complete')
  const [selectedId, setSelectedId] = useState('detector')
  const [activeId, setActiveId] = useState(null)
  const [playing, setPlaying] = useState(false)
  const [fullscreen, setFullscreen] = useState(false)
  const [zoom, setZoom] = useState(1)
  const selected = allNodes.find((node) => node.id === selectedId) || N.detector
  const SelectedIcon = selected.icon
  const sequence = mode === 'training' ? trainingSequence : mode === 'inference' ? inferenceSequence : completeSequence
  const activeIndex = Math.max(0, sequence.indexOf(activeId))

  useEffect(() => {
    if (!playing) return undefined
    const timer = setInterval(() => {
      setActiveId((current) => {
        const index = sequence.indexOf(current)
        const next = sequence[(index + 1) % sequence.length]
        if (index === sequence.length - 1) setPlaying(false)
        return next
      })
    }, 1450)
    return () => clearInterval(timer)
  }, [mode, playing, sequence])

  useEffect(() => {
    if (!fullscreen) return undefined
    const onKey = (event) => { if (event.key === 'Escape') setFullscreen(false); if (event.key === '+' || event.key === '=') setZoom((value) => Math.min(1.25, value + .05)); if (event.key === '-') setZoom((value) => Math.max(.75, value - .05)) }
    window.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => { window.removeEventListener('keydown', onKey); document.body.style.overflow = '' }
  }, [fullscreen])

  const chooseMode = (next) => { setMode(next); setPlaying(false); setActiveId(null); setSelectedId(next === 'training' ? 'train' : next === 'inference' ? 'detector' : 'detector') }
  const selectNode = (id) => { setSelectedId(id); setActiveId(id) }
  const play = () => { setActiveId(sequence[0]); setSelectedId(sequence[0]); setPlaying(true) }
  const reset = () => { setPlaying(false); setActiveId(null); setSelectedId(mode === 'training' ? 'train' : mode === 'inference' ? 'detector' : 'detector') }
  const step = (delta) => { const next = Math.max(0, Math.min(sequence.length - 1, activeIndex + delta)); setActiveId(sequence[next]); setSelectedId(sequence[next]); setPlaying(false) }

  const content = <div className="architecture-explorer"><div className="architecture-toolbar"><div className="architecture-tabs" role="tablist" aria-label="Architecture view"><button type="button" className={mode === 'complete' ? 'is-active' : ''} onClick={() => chooseMode('complete')}>Complete Architecture</button><button type="button" className={mode === 'training' ? 'is-active' : ''} onClick={() => chooseMode('training')}>Training Pipeline</button><button type="button" className={mode === 'inference' ? 'is-active' : ''} onClick={() => chooseMode('inference')}>Inference Pipeline</button></div><div className="architecture-controls"><button type="button" onClick={playing ? () => setPlaying(false) : play}>{playing ? <Pause size={14} /> : <Play size={14} />}{playing ? 'Pause' : 'Play workflow'}</button><button type="button" onClick={reset} title="Reset workflow"><RotateCcw size={14} />Reset</button><button type="button" onClick={() => setFullscreen(true)} title="Open fullscreen"><Expand size={14} />Fullscreen</button></div></div><div className="architecture-progress"><span style={{ width: activeId ? `${((activeIndex + 1) / sequence.length) * 100}%` : '0%' }} /><div><span>{activeId ? `Workflow step ${activeIndex + 1} of ${sequence.length}` : 'Select a component or play the workflow'}</span><span>{activeId ? selected.title : 'Interactive architecture'}</span></div></div><div className="architecture-canvas"><Diagram mode={mode} selectedId={selectedId} activeId={activeId} onSelect={selectNode} /></div><div className="architecture-step-controls"><button type="button" onClick={() => step(-1)} disabled={!activeId || activeIndex === 0}><ChevronLeft size={15} />Previous</button><button type="button" onClick={() => step(1)} disabled={!activeId || activeIndex === sequence.length - 1}>Next<ChevronRight size={15} /></button></div><div className="architecture-detail"><div className="architecture-detail-heading"><span className="architecture-detail-icon"><SelectedIcon size={19} /></span><div><div className="arch-group-eyebrow">Selected component</div><h3>{selected.title}</h3><p>{selected.tech}</p></div></div><div className="architecture-detail-grid"><div><span>Purpose</span><p>{selected.purpose}</p></div><div><span>Input</span><p>{selected.input}</p></div><div><span>Output</span><p>{selected.output}</p></div><div><span>Why it matters</span><p>{selected.why}</p></div></div></div></div>

  return <section id="architecture" className={`border-y border-ink-700 bg-ink-900/30 py-24 ${fullscreen ? 'architecture-fullscreen-host' : ''}`}><div className="mx-auto max-w-[1440px] px-4 sm:px-6"><div className="reveal mx-auto max-w-2xl text-center"><div className="text-xs font-mono uppercase tracking-[.2em] text-signal">System map</div><h2 className="mt-3 text-3xl font-semibold sm:text-4xl">Behind the Intelligence</h2><p className="mt-4 text-slate-400 leading-relaxed">Explore the architecture powering intelligent industrial quality inspection.</p></div><div className="mt-12">{content}</div></div>{fullscreen && <div className="architecture-modal"><div className="architecture-modal-bar"><div><span className="text-xs font-mono uppercase tracking-[.2em] text-signal">Presentation mode</span><h2 className="mt-1 text-xl font-semibold text-slate-50">Behind the Intelligence</h2></div><div className="architecture-controls"><button type="button" onClick={() => setZoom((value) => Math.max(.75, value - .05))}>−</button><span className="text-xs font-mono text-slate-400">{Math.round(zoom * 100)}%</span><button type="button" onClick={() => setZoom((value) => Math.min(1.25, value + .05))}>+</button><button type="button" onClick={() => setFullscreen(false)}><Minimize2 size={14} />Exit</button></div></div><div className="architecture-modal-scroll"><div style={{ transform: `scale(${zoom})`, transformOrigin: 'top center' }}>{content}</div></div></div>}</section>
}
