# Milestone 3 (Weeks 5 & 6): Defect Classification & Manufacturing Analytics

**Project:** VisionInspect AI, a platform for manufacturing defect detection and quality inspection
**Branch:** `milestone-3`, built on top of `milestone-2` and `milestone-1`

---

## 1. Requirements from the brief and where each one is done

| # | Milestone 3 requirement | Status | Where |
|---|---|:-:|---|
| 1 | Implement defect categorization workflows | ✅ | `backend/app/ml/classifier.py`, `ml/service.py` (`train_classifier`, `classify`): **15 classifiers covering 73 MVTec defect types** |
| 2 | Generate severity scoring reports and quality risk assessments | ✅ | `services/severity.py` (the brief's formula), severity panel for each part, inspection report, analytics |
| 3 | Build quality assessment modules | ✅ | `services/quality.py`: decision rules, confidence gate, manual review workflow, lot disposition |
| 4 | Generate production quality reports | ✅ | **Production Report** page with CSV, plus a printable **Inspection Report** for each batch |
| 5 | Build defect analytics dashboards | ✅ | **Defect Analytics** page: Pareto, severity mix, size vs severity, type × product heatmap, decisions |
| 6 | Develop trend monitoring workflows | ✅ | `services/analytics.py`: **SPC p-charts** with 3σ limits and 6 rules (including the Mann–Kendall drift test) that produce **alerts**, plus daily trend charts |

### Evaluation criteria for Milestone 3 (Week 6)

| Criterion | Status |
|---|:-:|
| Defect classification and manufacturing analytics dashboard implemented | ✅ |
| Quality assessment and severity scoring reports functional | ✅ |
| Production quality analytics generated successfully | ✅ |
| Trend monitoring workflows integrated | ✅ |

### Modules from the brief

| Module | Feature from the brief | Implementation |
|---|---|---|
| **5 Defect Classification** | Defect type classification | Softmax classifier on PatchCore features, one per product |
| | Severity scoring | Size × 30% + Location × 25% + Type × 25% + Confidence × 20% |
| | Defect categorization | Low / Medium / High / Critical levels |
| | Confidence analysis | Detection certainty × type probability, with manual review below 70 |
| **6 Quality Control** | Pass/fail decision generation | PASS / ACCEPT / REVIEW / REWORK / REJECT, plus lot disposition |
| | Inspection reporting | Printable inspection report for each batch, with sign-off lines |
| | Quality recommendations | Recommendations for each lot and product line |
| | Production monitoring | Production report, SPC, alerts |
| **7 Analytics** | Defect trend analysis | Daily trends and a control chart for each line |
| | Production quality reports | Production Report page with CSV |
| | Inspection statistics | Yield, decisions, Pareto, severity mix |
| | Operational insights | Automatically generated insights and alerts |

---

## 2. Defect type classification (Module 5)

**The data problem.** MVTec AD's *training* split only has good parts. Defect-type labels exist only in the *test* split, as folders like `test/crack/` and `test/scratch/`. So the classifier is trained on those labelled defects and evaluated with **stratified 5-fold cross-validation**. Every reported number comes from images the classifier didn't train on.

**Model** (`ml/classifier.py`): the classifier reuses the PatchCore ResNet-18 backbone, so no extra network is needed.

The descriptor for each image is 771 numbers:
- the mean of the **16 most anomalous patch features**, which captures what the defect itself looks like
- the mean of **all patch features**, which gives global context and helps with logical defects such as a swapped cable or the wrong pill type
- 3 anomaly statistics: the maximum and top-16 mean (relative to the threshold), and the share of anomalous patches

It's classified by **multinomial logistic regression** with L2 regularisation, trained with L-BFGS in PyTorch. Its probabilities give the **type confidence**.

### Results (cross-validated, all 15 categories, 1,258 labelled defect images)

| Category | Defect types | Labelled defects | CV accuracy | Macro-F1 | Share ≥70% confident | Accuracy when confident |
|---|--:|--:|--:|--:|--:|--:|
| `bottle` | 3 | 63 | 85.7 | 85.5 | 93.7 | 88.1 |
| `cable` | 8 | 92 | 87.0 | 84.2 | 81.5 | 93.3 |
| `capsule` | 5 | 109 | 78.9 | 79.3 | 68.8 | 89.3 |
| `carpet` | 5 | 89 | 87.6 | 87.4 | 83.2 | 91.9 |
| `grid` | 5 | 57 | 52.6 | 52.7 | 61.4 | 57.1 |
| `hazelnut` | 4 | 70 | 90.0 | 90.1 | 88.6 | 95.2 |
| `leather` | 5 | 92 | 95.7 | 95.7 | 93.5 | 98.8 |
| `metal_nut` | 4 | 93 | 97.9 | 97.9 | 93.5 | 97.7 |
| `pill` | 7 | 141 | 71.6 | 74.1 | 65.2 | 84.8 |
| `screw` | 5 | 119 | 72.3 | 71.9 | 76.5 | 76.9 |
| `tile` | 5 | 84 | 95.2 | 95.1 | 94.0 | 98.7 |
| `toothbrush` | 1 | 30 | 100.0 | 100.0 | 100.0 | 100.0 |
| `transistor` | 4 | 40 | 80.0 | 80.4 | 77.5 | 90.3 |
| `wood` | 5 | 60 | 85.0 | 83.2 | 83.3 | 92.0 |
| `zipper` | 7 | 119 | 80.7 | 77.6 | 74.8 | 85.4 |
| **14 multi-type categories** | 72 | 1228 | **82.7** (weighted) | **82.5** (mean) | 80.2 | **89.5** |

**What the numbers mean**
- **Toothbrush** has only one defect type, so its 100% is trivial. It's left out of the summary row.
- When the classifier is **≥70% confident** (about 80% of parts), it's right **89.5%** of the time. That's the evidence behind the brief's rule: *confidence below 70 → manual review*. Uncertain parts go to a person instead of getting an automatic decision.
- **Grid (52.6%)** is the weak spot. Its five defect types (bent, broken, glue, metal contamination, thread) look alike on a repeating mesh, and there are only about 11 examples of each. Most grid defects are therefore routed to manual review.

---

## 3. Severity scoring framework (Module 5): the brief's formula, exactly

```
Severity = Size × 30% + Location × 25% + Defect type × 25% + Confidence × 20%
Critical 80–100 · High 60–79 · Medium 40–59 · Low 0–39 · Confidence < 70 → manual review
```

| Sub-score | How it's calculated (`services/severity.py`) |
|---|---|
| **Size (30%)** | Total area of the outlined defect regions as a share of the image, on a **log scale**, because impact grows with the order of magnitude: 0.05% → 10, 0.5% → 40, 2% → 65, 8% → 90, 15% or more → 100 |
| **Location (25%)** | Each product has a **critical-zone profile**. *centre* (pill imprint, transistor die, screw shank…): 95 at the centre falling to 40 at the edge. *periphery* (bottle rim, metal-nut flanks, toothbrush tips): 40 at the centre rising to 95 at the edge. *uniform* textures (carpet, leather, tile, wood, grid): 60. Each additional separate region adds 3 points, up to 10. |
| **Defect type (25%)** | A seriousness table covering **all 73 MVTec defect types**: structural or missing parts score highest (missing wire, cable swap: 100; broken_large, crack: 90–95), then process faults (contamination: 65; glue: 55), then cosmetic marks (color: 35; gray stroke: 30) |
| **Confidence (20%)** | `100 × √(detection certainty × type probability)`, where detection certainty = sigmoid((anomaly score − 50) / 6). A clear anomaly with an unambiguous type scores high; a borderline score or an uncertain type scores low. |

> **A note on the brief's worked example.** The brief gives Size 85, Location 90, Type 95 and Confidence 92, and states the result as **88**. Its own formula gives 0.30·85 + 0.25·90 + 0.25·95 + 0.20·92 = **90.15**. That's still **Critical**, so the decision doesn't change. The platform implements the formula exactly, and a unit test checks this example. The landing page animation now shows 90.2.

The rules in force are shown at `GET /api/quality/config`, so every score can be explained.

---

## 4. Quality control (Module 6)

### Decision rules for each part (`services/quality.py`)
| Condition | Decision | Action |
|---|---|---|
| No defect detected | **PASS** | Release to the next production stage |
| Defect, severity Low (0–39) | **ACCEPT** | Minor cosmetic defect: accept and log |
| Defect, severity Medium (40–59) | **REVIEW** | Hold for inspection review |
| Defect, severity High (60–79) | **REWORK** | Send to the repair or rework station |
| Defect, severity Critical (80–100) | **REJECT** | Reject the product and trigger the quality inspection workflow |
| **Confidence < 70**, any defect | **REVIEW** | Manual review, with the rule-based suggestion kept as `proposed_decision` |

### Manual review workflow
- The **Review Queue** page lists every held part, most severe first. For each one it shows the image next to its heatmap, the classifier's top 3 candidate types, the four sub-scores and the suggested decision.
- Reviewers record **Pass, Accept, Rework or Reject**, with an optional note. Keys **1–4** decide and the arrow keys move between parts. Each decision is saved with who made it and when.
- Quality engineers and **factory supervisors** can both sign off. A reviewer's decision overrides the automatic one, and the audit trail is kept.

### Lot (batch) disposition
Released / Conditional (100% sort needed) / Rejected / On hold, based on:
- the failure rate compared with the AQL (5%)
- whether any part is critical
- whether any part is still waiting for review

It's shown on every batch, in the inspection report, and used in the production report.

---

## 5. Reports and analytics (Module 7)

| Page | What it shows |
|---|---|
| **Inspection Report** (`/app/batches/:id/report`) | A printable report you can save as PDF. It has the lot disposition, counts by decision, severity and defect type, a **check against ground truth** (detection and type agreement), recommendations, a **table of every part** (score, type and probability, severity, decision, action) and **signature lines**. |
| **Production Report** | For each product line: batches, inspected, **yield**, failures, critical and high counts, top defect, mean severity and review backlog. Also KPIs, **operational insights**, process-control alerts and a CSV export. |
| **Defect Analytics** | First-pass yield KPIs, **trend alerts**, a **defect Pareto** (with cumulative % and an 80% line), severity distribution with mean sub-scores, a **p-chart**, a daily trend (defect rate and mean severity), **defect size vs severity**, a **defect type × product heatmap**, and a breakdown of decisions. |
| **Review Queue** | Described in section 4. |
| **Batch view and image viewer** | Lot disposition banner, decision and defect-type chips on every part, and a **classification and severity panel** with the 4 sub-scores, their weights and quick review buttons. |
| **Detection Models** | Each model's report now includes the **classifier's cross-validation results**: accuracy, macro-F1, confident share and accuracy when confident, plus a **confusion matrix** with recall for each type. |

### Trend monitoring: statistical process control (`services/analytics.py`)
- **p-chart for each product line.** It plots the **nonconforming (defective) fraction**, and each subgroup is one inspection batch. The centre line p̄ is the overall defect rate, and the control limits are p̄ ± 3·√(p̄(1−p̄)/nᵢ), with a 2σ warning limit.
- **Six rules that create alerts:**
  1. **One point above the 3σ upper limit**, which signals special-cause variation (critical)
  2. **2 of 3 consecutive points above the 2σ warning limit** (warning)
  3. **7 consecutive points above the centre line**, meaning the process mean has shifted (warning)
  4. **6 consecutive rises**, meaning the process is drifting (warning)
  5. **Mann–Kendall trend test**: a significant upward trend (p < 0.01) over the last 10 batches catches gradual drift that the rules above miss (warning, raised once)
  6. **Cluster of critical defects**: at least 3 critical parts and at least 30% of the batch (warning)
- Each line is reported as in control, warning or out of control. Alerts appear on the Defect Analytics and Production Report pages.

### Validation on simulated production history
`scripts/simulate_production.py` simulates **10 days on 5 production lines** (bottle, metal_nut, screw, hazelnut, transistor), with 8 parts per batch.

**How it was set up**
- Every part is a **real MVTec AD test image** captured through the line-camera simulation, and it goes through the **real models**: detection, then classification, then severity, then the decision.
- Only the timestamps are back-dated, and the defect mix for each day is scripted.
- **Screw** was set to **drift worse** (tool wear: from 10% to 64% defective parts), and **transistor** to **improve slowly**.
- Simulated batches are named `SIM · …` so they're easy to tell apart.

**Results** (451 parts across 53 batches, including the earlier non-simulated batches):

| Check | Result |
|---|---|
| Screw drift | **Detected** by the Mann–Kendall rule at batch #31 (τ = 0.75, p < 0.01), several days before the end of the run. The classic rules missed it: the rise is a staircase with plateaus, so there's no strict 6-point rising run, and with 8 parts per batch no single point crosses 3σ. That's why the Mann–Kendall test was added. |
| Stable lines (metal_nut, hazelnut) | No drift alert (τ = +0.09 and −0.24) |
| Improving line (transistor) | Downward trend τ = −0.47. Correctly *not* alerted, since an improvement isn't a problem. |
| Special cause | Bottle batch #2, the MVTec test set at 78% defective, is **beyond its 3σ upper control limit (60%)** compared with normal bottle production, and is correctly flagged as critical |
| Clusters of critical defects | 3 batches where at least 3 parts and at least 30% of the batch were critical were flagged as warnings |
| Production report | Yield 74.5%. Hazelnut is the most stable line (86%), and bottle has the highest failure rate (top defect: broken_small). 8 parts were held for review. |
| Review workflow | Checked in the browser: a part held for review whose ground truth was *good* (a false alarm) was signed off as PASS with keyboard shortcut 1 and left the queue |

### Known limitations (to address in Milestone 4)
- **Severity skews high** (mean 77.9; few Low or Medium parts). The **size** sub-score uses the area of the anomaly heatmap, and the heatmap's smoothing (σ = 4) makes defects look larger than they really are (mean size score 86). The fix is to calibrate the size curve against MVTec's ground-truth mask areas. That's planned for Milestone 4's model tuning, rather than tuning it blindly now.
- **The classifier has learned from MVTec's test-split defects**, because no other labelled defects exist. Its reported accuracy is cross-validated, so it's honest. But live predictions on those same test images (including the simulation) have been seen during the final fit, so live type agreement there is optimistic.
- **Location profiles** (centre, periphery or uniform for each product) are engineering assumptions, documented in `severity.py`. A real plant would draw critical zones for each part drawing.

---

## 6. New API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/quality/config` | The weights, levels, review threshold, defect-type seriousness table, location profiles, actions and AQL in force |
| GET | `/api/quality/review-queue?state=pending\|resolved` | Parts held for review, or already reviewed |
| POST | `/api/quality/assessments/{image_id}/review` | Record a reviewer's decision (`pass`, `accept`, `rework` or `reject`) with a note |
| GET | `/api/batches/{id}/report` | The inspection report data for a lot |
| GET | `/api/analytics/defects?category=&days=` | Pareto, severity, decisions, matrix, scatter, trends and mean sub-scores |
| GET | `/api/analytics/spc?category=&last=` | p-charts, rule violations, alerts and control status for each line |
| GET | `/api/reports/production?days=&category=` (+ `.csv`) | The production quality report |
| GET | `/api/models/{category}/classifier` | Classifier cross-validation metrics and confusion matrix |

Changed endpoints:
- Images now include `assessment`, and batches include `disposition`.
- Training from the UI now trains the detector and then the classifier.
- Every inspection now runs detection, then classification, then severity, then the decision.

## 7. Database
- New table **`quality_assessments`**, with one row per inspected image:
  - defect type, type probability and top 3 types, classifier version
  - the 4 sub-scores, severity score and level
  - proposed decision, decision and final decision, action
  - review status, reviewer, time and note
- It's added to existing databases automatically at startup.

## 8. Tests
There are now **57 pytest tests, and all pass**. The 24 new ones (in `tests/test_milestone3.py`) cover:
- **Severity framework:** the weights match the brief, the **brief's worked example gives 90.15 = Critical**, all 8 level boundaries, the size score is monotonic and stays within bounds, the type and location ordering (centre-critical vs rim-critical vs uniform), and low confidence triggers review
- **Decision rules:** pass, critical → reject, low confidence → review, and lot disposition for released, on hold, rejected, conditional and not inspected
- **Classifier:** cross-validation on data that's easy to separate, and training on the synthetic dataset
- **End to end:** every inspected part gets an assessment, the review workflow (including bad input and the audit trail), the inspection report, defect analytics, SPC (**an out-of-control batch, a slow drift, a stair-step drift caught by Mann–Kendall exactly once, and a stable process with no alerts**), the production report and CSV, and the config endpoint

## 9. New and changed files
```
backend/app/ml/classifier.py            descriptor, softmax classifier, stratified k-fold cross-validation
backend/app/services/severity.py        the brief's severity framework
backend/app/services/quality.py         decision rules, review workflow, lot disposition
backend/app/services/analytics.py       defect analytics, SPC p-charts + rules, production report, insights
backend/app/routers/quality.py          review, reports, analytics endpoints
backend/scripts/train_classifier.py
backend/scripts/simulate_production.py  back-dated production history using the real models
backend/models/<category>/classifier_metrics.json   cross-validation results for all 15 (classifier.pt is git-ignored)
backend/models/classifier_summary.json
backend/tests/test_milestone3.py
backend/app/models.py (+ QualityAssessment), schemas.py, ml/service.py, services/inspection.py, routers/batches.py, detection.py, main.py
frontend/src/pages/Analytics.jsx, ReviewQueue.jsx, ProductionReport.jsx, InspectionReport.jsx   (new)
frontend/src/pages/BatchDetail.jsx, Models.jsx, Landing.jsx, components/ui.jsx, InspectionVisual.jsx, AppShell.jsx, App.jsx, api.js, index.css (print styles)
```

## 10. How to reproduce
```bash
cd backend
python scripts/train_detector.py           # Milestone 2 detectors (about 1 min per category)
python scripts/train_classifier.py         # Milestone 3 classifiers (about 15 s per category)
python scripts/simulate_production.py      # optional: 10 days of simulated line history for trends and SPC
pytest                                     # 57 tests
```

## 11. Next: Milestone 4 (Weeks 7 & 8)
- Testing and validation, and tuning model performance and dashboard speed
- Deploying with Docker on AWS or Azure
- Technical documentation and the final demo
