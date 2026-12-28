# VisionInspect AI: User Guide

## Roles

| Role | What they can do |
|---|---|
| **Admin** | Everything, plus managing user accounts and roles |
| **Quality Engineer** | Upload images, import the dataset, run the line camera, run inspections, train models, review parts |
| **Factory Supervisor** | View every dashboard, report and image, and **sign off parts in the review queue**. Supervisors can't upload or run inspections. |

Sign in at `/login` with the account your admin created. The **Ctrl + K** command palette jumps to any page or batch.

**Theme and shortcuts:**
- **Theme:** click the sun/moon button (or press **T**) to switch between light and dark mode. Your choice is remembered; until you pick one, the app follows your computer's setting. Image viewers and the camera feed always stay dark, so defects are easy to see.
- **Shortcuts:** press **?** for the full list. **G** then a letter jumps to a page: **D** dashboard, **B** batches, **A** analytics, **R** review queue, **M** monitor, **P** production report, **U** upload, **C** camera.
- **Reduced motion:** if your system is set to reduce motion, the app turns its animations off.

---

## Typical workflow

```
Acquire images ─► Inspect ─► Review the uncertain parts ─► Release the lot ─► Monitor trends
 (Upload / Dataset / Camera)  (batch page)  (Review Queue)   (Inspection Report)   (Analytics / Production Report)
```

### 1. Acquire images
- **Upload Images:** drag in product photos (PNG, JPG, BMP or TIFF; up to 100 per batch, 15 MB each), pick the product category, then upload. Every image is checked at intake:
  - **rejected** if it's corrupt, blank, or too small
  - given a **warning** if it's blurry, or too dark or bright
  - **skipped** if it's an exact duplicate of an earlier upload
- **MVTec Dataset:** click a product card to see its defect types, then import labelled images from the test split (good and defective) or the training split (good only).
- **Line Camera:** choose a product, a station, the number of frames and a defect rate, then press **Capture**. Frames arrive one at a time and are **inspected automatically**, each stamped PASS or REJECT.

### 2. Inspect a batch
Open the batch from **Inspection Batches**, then click **Run inspection**. The progress bar fills as the model works through the batch, at about 8 images per second on a CPU.

Each part gets:
- **an anomaly score** from 0 to 100 (50 is the threshold), with a heatmap and boxes around each defect
- **a defect type**, such as *crack* or *scratch*, with its probability
- **a severity score** and level (Low / Medium / High / Critical), calculated as **size × 30% + location × 25% + type × 25% + confidence × 20%**
- **a decision:**

| Decision | When | Action |
|---|---|---|
| PASS | No defect detected | Release |
| ACCEPT | Low severity | Cosmetic: accept and log |
| REVIEW | Medium severity, **or confidence below 70** | A person decides in the Review Queue |
| REWORK | High severity | Send for repair |
| REJECT | Critical severity | Scrap and trigger the inspection workflow |

Click any image to open the **viewer**:
- **←** and **→** move between images
- **H** toggles the heatmap
- **M** toggles MVTec's ground-truth mask
- **+** and **−** zoom

The side panel shows the severity breakdown and lets you review the part straight away.

The banner above the grid shows the **lot disposition**:
- **Released:** the failure rate is at or below the 5% AQL
- **Conditional:** a 100% sort is needed
- **Rejected:** failures are above the AQL and include critical defects
- **On hold:** parts are still waiting for review

**Inspection report** opens a printable report for the lot, with signature lines.

### 3. Review queue
These are parts the model wasn't sure about. Each one shows the image next to its heatmap, the classifier's top 3 guesses, the four sub-scores and the suggested decision.
- Decide with **1 Pass · 2 Accept · 3 Rework · 4 Reject**, or click the buttons. Use **↑** and **↓** to move between parts.
- An optional note is saved with your name and the time.

### 4. Monitor
| Page | Use it to |
|---|---|
| **Overview** | See intake volumes, validation outcomes and recent batches |
| **Inspection Monitor** | See live detection KPIs, a confusion matrix against known labels, the score histogram and the latest defects. It refreshes every 5 s. |
| **Defect Analytics** | See a Pareto chart of defect types, severity mix, a **p-chart for each product line** and **trend alerts** |
| **Production Report** | See yield, failures, critical defects, top defect and review backlog for each product line. Includes insights and a CSV export. |
| **Image Quality** | Get sharpness, exposure, noise and texture statistics, with outliers and recommendations. Includes a CSV export. |

#### Trend alerts (statistical process control)
| Alert | Meaning | What to do |
|---|---|---|
| Above the upper control limit (critical) | One batch is far worse than normal | Look for a one-off cause: a material lot, a setup change, an operator |
| 2 of 3 points above the 2σ warning | Early sign of a shift | Watch closely |
| 7 batches in a row above average | The process mean has shifted | Check settings and materials |
| 6 rising points, or a **Mann–Kendall drift** | Gradual deterioration | Check tool wear and calibration |
| Cluster of critical defects | At least 3 critical parts and at least 30% of one batch | Stop and inspect the equipment |

### 5. Models (engineers)
**Detection Models** shows each product's detector and classifier, with their accuracy, a score distribution and a confusion matrix. **Train model** retrains a product in the background in about 1–2 minutes, and needs the MVTec dataset to be loaded.

### 6. Processing Lab
Try the preprocessing pipeline on any stored image:
- noise removal: median, Gaussian, bilateral or NL-means
- enhancement: CLAHE, equalisation or gamma, plus sharpening

Each stage is shown next to the original, along with the measured features before and after.

### 7. Users & Roles (admin)
Create accounts, change roles, and turn accounts on or off. You can't demote or disable your own account.
