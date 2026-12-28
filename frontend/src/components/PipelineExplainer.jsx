import { useEffect, useState } from 'react'
import { ArrowRight, BrainCircuit, CheckCircle2, ChevronLeft, ChevronRight, CircleDot, Database, FileBarChart, Gauge, Image, Layers3, Pause, Play, RotateCcw, ScanSearch, ShieldCheck, Tags, Expand, Minimize2 } from 'lucide-react'
import { SHOWCASE_EXAMPLES } from '../landingEvidence.js'

const example = SHOWCASE_EXAMPLES[0]

const INFERENCE = [
  { id: 'input', number: '01', title: 'Image enters', short: 'Upload / MVTec / camera', icon: Image, visual: example.original, tech: 'ImageSource + ingest_image()', input: 'PNG, JPG, BMP or TIFF', output: 'Pending InspectionImage row', body: 'The same ingest path accepts a user upload, a labelled MVTec import or the benchmark camera simulator.' },
  { id: 'validate', number: '02', title: 'Validate + transform', short: 'OpenCV + model input', icon: ShieldCheck, visual: '/showcase/bottle-broken-large-model-input.png', tech: 'image_validation.py · resize 224 · ImageNet normalize', input: 'Raw image bytes', output: 'Validated 224px tensor', body: 'The service rejects unreadable, tiny, blank or duplicate files. PatchCore then resizes to 224 px and applies ImageNet normalization.' },
  { id: 'features', number: '03', title: 'Extract features', short: 'ResNet-18 layer2 + layer3', icon: BrainCircuit, visual: '/showcase/bottle-broken-large-features.png', tech: '384-dim spatial patch descriptors', input: 'Normalized image tensor', output: 'Local patch feature grid', body: 'The frozen ImageNet ResNet-18 trunk combines layer2 and layer3 features so each patch carries texture and context.' },
  { id: 'detect', number: '04', title: 'Score normality', short: 'PatchCore nearest neighbour', icon: Layers3, visual: example.heatmap, tech: 'model.pt · memory bank · calibrated threshold', input: 'Feature grid + category model', output: 'Anomaly score + anomaly map', body: 'Each patch is compared with the category memory bank. Distance from normal becomes the image score and spatial anomaly map.' },
  { id: 'localize', number: '05', title: 'Localize evidence', short: 'Heatmap + connected regions', icon: ScanSearch, visual: example.regions, tech: 'pixel threshold · morphology · connected components', input: 'Anomaly map + pixel threshold', output: 'Transparent heatmap + region boxes', body: 'The map is smoothed, thresholded and converted into relative boxes. This is the visible evidence shown to the operator.' },
  { id: 'classify', number: '06', title: 'Name the defect', short: 'Softmax top-k classifier', icon: Tags, visual: example.regions, tech: 'classifier.pt · shared detector features', input: 'Flagged image + detector features', output: 'Defect type + probability', body: 'Only flagged images go through the category classifier. It reuses detector features and returns the top defect type and alternatives.' },
  { id: 'severity', number: '07', title: 'Assess severity', short: 'Explainable weighted score', icon: Gauge, visual: example.regions, tech: 'size 30 · location 25 · type 25 · confidence 20', input: 'Regions + type + confidence', output: '0–100 score + severity level', body: 'The quality service combines calibrated area, product location profile, defect seriousness and confidence into a transparent score.' },
  { id: 'decision', number: '08', title: 'Make the decision', short: 'QC action + review', icon: CheckCircle2, visual: example.regions, tech: 'PASS · ACCEPT · REVIEW · REWORK · REJECT', input: 'Severity assessment', output: 'Decision + review record', body: 'Low-confidence results go to human review. The final decision, report and analytics record are then available in the React console.' },
]

const TRAINING = [
  { id: 't-data', number: '01', title: 'MVTec train/good', short: 'Normal reference images', icon: Database, visual: '/showcase/bottle-good-original.png', tech: 'mvtec.py · 15 product categories', input: 'MVTec AD folders', output: 'Defect-free training images', body: 'Detector training uses only train/good images. Defect labels stay in the test split for evaluation and classifier cross-validation.' },
  { id: 't-features', number: '02', title: 'Build patch features', short: 'Frozen ResNet-18', icon: BrainCircuit, visual: '/showcase/bottle-good-features.png', tech: 'layer2 + layer3 · 384 channels', input: 'Good product images', output: 'Normal patch descriptors', body: 'The same feature extractor used at inference describes every normal training image as a spatial patch grid.' },
  { id: 't-memory', number: '03', title: 'Select normal memory', short: 'Greedy k-center coreset', icon: Layers3, visual: '/showcase/bottle-good-features.png', tech: 'PatchCore memory bank', input: 'Normal descriptors', output: 'model.pt memory bank', body: 'Greedy k-center selection keeps representative normal patches and makes nearest-neighbour scoring practical on CPU.' },
  { id: 't-calibrate', number: '04', title: 'Calibrate thresholds', short: 'Held-out good images', icon: Gauge, visual: '/showcase/bottle-good-model-input.png', tech: '3σ image threshold · 99.9% pixel threshold', input: 'Held-out normal scores/maps', output: 'Image + pixel thresholds', body: 'Thresholds are learned without defect labels, controlling the boundary between normal variation and anomaly evidence.' },
  { id: 't-classifier', number: '05', title: 'Fit defect classifier', short: '5-fold cross-validation', icon: Tags, visual: '/showcase/bottle-broken-large-features.png', tech: 'Softmax top-k · labelled test defects', input: 'Defect labels + detector features', output: 'classifier.pt + CV metrics', body: 'The classifier learns category-specific defect names from labelled defective test images and reports stratified cross-validation.' },
  { id: 't-artifacts', number: '06', title: 'Save evidence', short: 'Runtime-ready artifacts', icon: FileBarChart, visual: '/showcase/bottle-broken-large-heatmap.png', tech: 'metrics.json · validation.json · benchmark.json', input: 'Predictions + MVTec masks', output: 'Models, metrics and reports', body: 'The saved artifacts are what the FastAPI runtime loads. The notebooks are research records, not an application dependency.' },
]

const ALL = [...INFERENCE, ...TRAINING]

function StageVisual({ stage, mode }) {
  const [imageReady, setImageReady] = useState(false)
  useEffect(() => setImageReady(false), [stage.id])
  return <div className={`pipeline-visual pipeline-visual-${stage.id}`}><div className="pipeline-scan-beam" /><div className="pipeline-particles"><i /><i /><i /><i /><i /></div><div className="pipeline-image-frame"><img src={stage.visual} alt={`${stage.title} visual for ${mode === 'training' ? 'training' : 'inference'}`} className={imageReady ? 'is-ready' : ''} onLoad={() => setImageReady(true)} /><div className="pipeline-image-label"><span>{mode === 'training' ? 'TRAINING VIEW' : 'INFERENCE VIEW'}</span><span>{stage.number} / {mode === 'training' ? TRAINING.length : INFERENCE.length}</span></div></div>{stage.id === 'decision' && <div className="pipeline-decision-stamp"><CheckCircle2 size={16} />REJECT · CRITICAL</div>}{stage.id === 'classify' && <div className="pipeline-floating-chip"><Tags size={14} />broken_large · 99.86%</div>}{stage.id === 'severity' && <div className="pipeline-score-orbit"><span>86.9</span><small>critical</small></div>}</div>
}

function ContextPopup({ stage, step, total }) {
  return <div className="pipeline-context" key={`${stage.id}-${step}`}><div className="pipeline-context-top"><span className="pipeline-context-kicker">Stage {stage.number} · {step + 1}/{total}</span><span className="pipeline-context-live"><CircleDot size={11} />active</span></div><h3>{stage.title}</h3><p className="pipeline-context-tech">{stage.tech}</p><p className="pipeline-context-body">{stage.body}</p><div className="pipeline-context-io"><div><span>Input</span><b>{stage.input}</b></div><ArrowRight size={14} /><div><span>Output</span><b>{stage.output}</b></div></div></div>
}

function StageRail({ stages, active, onSelect }) {
  return <div className="pipeline-rail">{stages.map((stage, index) => <button type="button" key={stage.id} onClick={() => onSelect(index)} className={`pipeline-rail-step ${active === index ? 'is-active' : ''} ${index < active ? 'is-past' : ''}`}><span className="pipeline-rail-number">{stage.number}</span><span><b>{stage.title}</b><small>{stage.short}</small></span></button>)}</div>
}

function TrainingNote() { return <div className="pipeline-training-note"><Database size={15} /><span><b>Training uses normal images.</b> Defect labels are used only for evaluation and the defect-type classifier.</span></div> }

export default function PipelineExplainer() {
  const [mode, setMode] = useState('inference')
  const [active, setActive] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [fullscreen, setFullscreen] = useState(false)
  const stages = mode === 'inference' ? INFERENCE : TRAINING
  const stage = stages[active]
  const progress = ((active + 1) / stages.length) * 100
  const nextMode = (next) => { setMode(next); setActive(0); setPlaying(false) }
  const play = () => { setActive(0); setPlaying(true) }
  const reset = () => { setActive(0); setPlaying(false) }
  const move = (delta) => { setActive((value) => Math.max(0, Math.min(stages.length - 1, value + delta))); setPlaying(false) }
  useEffect(() => {
    if (!playing) return undefined
    const timer = setInterval(() => setActive((value) => {
      if (value >= stages.length - 1) { setPlaying(false); return value }
      return value + 1
    }), 2400)
    return () => clearInterval(timer)
  }, [playing, stages.length])
  useEffect(() => {
    if (!fullscreen) return undefined
    const onKey = (event) => { if (event.key === 'Escape') setFullscreen(false); if (event.key === 'ArrowRight') { setActive((value) => Math.min(stages.length - 1, value + 1)); setPlaying(false) }; if (event.key === 'ArrowLeft') { setActive((value) => Math.max(0, value - 1)); setPlaying(false) } }
    window.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => { window.removeEventListener('keydown', onKey); document.body.style.overflow = '' }
  }, [fullscreen, mode, stages.length])

  const content = <div className="pipeline-explainer"><div className="pipeline-toolbar"><div className="pipeline-tabs"><button type="button" className={mode === 'inference' ? 'is-active' : ''} onClick={() => nextMode('inference')}>Inference walkthrough</button><button type="button" className={mode === 'training' ? 'is-active' : ''} onClick={() => nextMode('training')}>Model training</button></div><div className="pipeline-actions"><button type="button" onClick={playing ? () => setPlaying(false) : play}>{playing ? <Pause size={14} /> : <Play size={14} />}{playing ? 'Pause' : 'Play workflow'}</button><button type="button" onClick={reset}><RotateCcw size={14} />Replay</button><button type="button" onClick={() => setFullscreen(true)}><Expand size={14} />Fullscreen</button></div></div><div className="pipeline-progress"><span style={{ width: `${progress}%` }} /><div><b>{stage.number} · {stage.title}</b><span>{playing ? 'workflow running' : 'select a stage to inspect it'}</span></div></div><div className="pipeline-layout"><StageRail stages={stages} active={active} onSelect={(index) => { setActive(index); setPlaying(false) }} /><div className="pipeline-stage-area"><div className="pipeline-stage-header"><div><span className="pipeline-kicker">{mode === 'inference' ? 'Actual runtime path' : 'Actual Python training path'}</span><h3>{mode === 'inference' ? 'Watch one product image become a quality decision' : 'Watch normal images become runtime model artifacts'}</h3></div><span className="pipeline-benchmark-pill">{mode === 'inference' ? 'MVTec bottle / broken_large' : 'PatchCore · ResNet-18'}</span></div><StageVisual stage={stage} mode={mode} /><ContextPopup stage={stage} step={active} total={stages.length} />{mode === 'training' && <TrainingNote />}<div className="pipeline-manual"><button type="button" onClick={() => move(-1)} disabled={active === 0}><ChevronLeft size={15} />Previous</button><button type="button" onClick={() => move(1)} disabled={active === stages.length - 1}>Next<ChevronRight size={15} /></button></div></div></div></div>

  return <section id="architecture" className="border-y border-ink-700 bg-ink-900/30 py-24"><div className="mx-auto max-w-[1380px] px-4 sm:px-6"><div className="reveal mx-auto max-w-2xl text-center"><div className="text-xs font-mono uppercase tracking-[.2em] text-signal">System walkthrough</div><h2 className="mt-3 text-3xl font-semibold sm:text-4xl">Behind the Intelligence</h2><p className="mt-4 text-slate-400 leading-relaxed">Watch a real MVTec image travel through the implemented Python pipeline—from input to evidence to quality decision.</p></div><div className="mt-12">{content}</div></div>{fullscreen && <div className="pipeline-modal"><div className="pipeline-modal-bar"><div><span className="text-xs font-mono uppercase tracking-[.2em] text-signal">Presentation mode</span><h2 className="mt-1 text-xl font-semibold text-slate-50">Behind the Intelligence</h2></div><button type="button" onClick={() => setFullscreen(false)}><Minimize2 size={15} />Exit fullscreen</button></div><div className="pipeline-modal-content">{content}</div></div>}</section>
}
