// Public landing-page evidence generated from the repository's committed Python metrics
// and the existing MVTec/weight files. These are benchmark artifacts, not live user data.
export const CATEGORY_RESULTS = [
  { category: 'bottle', ap: 1.000, precision: 1.000, recall: .984, f1: .992, localization: .984, classifier: .857 },
  { category: 'cable', ap: .992, precision: 1.000, recall: .750, f1: .857, localization: .750, classifier: .870 },
  { category: 'capsule', ap: .992, precision: 1.000, recall: .550, f1: .710, localization: .550, classifier: .789 },
  { category: 'carpet', ap: .991, precision: .965, recall: .933, f1: .949, localization: .933, classifier: .876 },
  { category: 'grid', ap: .976, precision: 1.000, recall: .509, f1: .674, localization: .509, classifier: .526 },
  { category: 'hazelnut', ap: 1.000, precision: 1.000, recall: .957, f1: .978, localization: .957, classifier: .900 },
  { category: 'leather', ap: 1.000, precision: .989, recall: 1.000, f1: .995, localization: 1.000, classifier: .957 },
  { category: 'metal_nut', ap: .998, precision: .979, recall: .989, f1: .984, localization: .989, classifier: .979 },
  { category: 'pill', ap: .985, precision: .988, recall: .582, f1: .732, localization: .567, classifier: .716 },
  { category: 'screw', ap: .954, precision: 1.000, recall: .504, f1: .670, localization: .487, classifier: .723 },
  { category: 'tile', ap: .999, precision: .987, recall: .893, f1: .938, localization: .893, classifier: .952 },
  { category: 'toothbrush', ap: .973, precision: .926, recall: .833, f1: .877, localization: .833, classifier: null },
  { category: 'transistor', ap: .996, precision: .974, recall: .950, f1: .962, localization: .950, classifier: .800 },
  { category: 'wood', ap: .998, precision: .967, recall: .983, f1: .975, localization: .983, classifier: .850 },
  { category: 'zipper', ap: .986, precision: .982, recall: .916, f1: .948, localization: .916, classifier: .807 },
]

export const SHOWCASE_EXAMPLES = [
  { id: 'bottle-broken-large', category: 'bottle', label: 'broken_large', source: 'MVTec AD test split', original: '/showcase/bottle-broken-large-original.png', heatmap: '/showcase/bottle-broken-large-heatmap.png', regions: '/showcase/bottle-broken-large-regions.png', groundTruth: '/showcase/bottle-broken-large-ground-truth.png', defective: true, score: 91.2, defectType: 'broken_large', typeProbability: 99.86, severity: 'critical', severityScore: 86.9, confidence: 99.9, decision: 'REJECT' },
  { id: 'bottle-good', category: 'bottle', label: 'good', source: 'MVTec AD test split', original: '/showcase/bottle-good-original.png', heatmap: '/showcase/bottle-good-heatmap.png', regions: '/showcase/bottle-good-regions.png', groundTruth: null, defective: false, score: 37.4, defectType: 'none', typeProbability: null, severity: 'none', severityScore: 0, confidence: 89.1, decision: 'PASS' },
  { id: 'metal-nut-bent', category: 'metal_nut', label: 'bent', source: 'MVTec AD test split', original: '/showcase/metal-nut-bent-original.png', heatmap: '/showcase/metal-nut-bent-heatmap.png', regions: '/showcase/metal-nut-bent-regions.png', groundTruth: '/showcase/metal-nut-bent-ground-truth.png', defective: true, score: 64.5, defectType: 'bent', typeProbability: 99.88, severity: 'critical', severityScore: 83.4, confidence: 95.8, decision: 'REJECT' },
]

export const HEADLINE_RESULTS = [
  ['98.9%', 'mean average precision', '15 MVTec categories · full test split'],
  ['97.4%', 'mean pixel AUROC', 'localization quality across categories'],
  ['82.7%', 'defect-type accuracy', '72 types · stratified 5-fold CV'],
  ['118 ms', 'full inspection pipeline', 'CPU benchmark · 900 px images'],
]
