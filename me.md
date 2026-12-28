# VisionInspect AI: the full story

> **Who this is for:** me (Tanisha Sharma), my mentor and evaluators, and any AI agent that needs the
> complete picture in one place: the problem, why I built it the way I did, every step, the full tech
> stack, how each part works, the results with real numbers, what went wrong and how I fixed it, and
> what comes next.
>
> **Live demo:** https://visioninspect-five.vercel.app (the frontend on Vercel; the backend on Azure is
> switched on for demos, see [SETUP.md](SETUP.md)) · **Repository:** `tanishasharma1827/infosysspringinternship`
> (default branch `main`) · **Internship:** Infosys Springboard

---

## 1. The problem

Factories still check a lot of products **by eye**. Manual visual inspection has three weaknesses:

| Problem | What it means on a production line |
|---|---|
| **Slow** | Every part needs a person's attention, so throughput is capped by how many inspectors there are. |
| **Inconsistent** | Two inspectors, or one tired inspector at the end of a shift, can judge the same defect differently. |
| **No data** | Decisions aren't recorded as data, so nobody sees a machine slowly drifting out of tolerance until scrap piles up. |

**The brief** asked for a platform that **automatically detects product defects from images, identifies quality issues, classifies defect types, and provides production analytics**. It specified 7 modules, a severity-scoring framework (size 30% · location 25% · type 25% · confidence 20%), and four milestones over 8 weeks.

## 2. My approach (the ideology behind the design)

These are the principles that shaped every decision:

1. **Build for how real factories work.** Real lines produce thousands of good parts and only a few, unpredictable defects. So the detector learns **only from defect-free parts** (unsupervised anomaly detection) instead of needing thousands of labelled defects.
2. **Every decision must be explainable.** A rejected part shows *where* the defect is (heatmap and boxes), *what* it is (type and probability), and *why* it got its severity (the four sub-scores, with their weights).
3. **Keep a human in the loop when unsure.** If confidence is below 70, the system does **not** guess. The part goes to a review queue, and a person decides, with the decision logged.
4. **Measure honestly.** Every number comes from a script on held-out data. Weaknesses are written down (subtle defects, logical defects) rather than hidden. Even the brief's own worked example was checked: it states 88, but its formula gives 90.15.
5. **Make it usable, not just accurate.** A quality engineer and a supervisor should be able to run it from a browser: clean UI, light and dark mode, keyboard shortcuts, printable reports.
6. **Make it run anywhere cheaply.** It runs on a CPU-only laptop with 8 GB RAM, and on a free-credit student cloud server.

> ✍️ *My personal motivation, in my own words (to fill in):*
> *Why this problem interested me, what I wanted to learn, and what I'm proudest of.*

---

## 3. Tech stack

| Layer | Technology (exact versions) | Why |
|---|---|---|
| Backend API | **Python 3.12–3.13**, **FastAPI 0.115.6**, Uvicorn 0.32.1, Pydantic Settings 2.6.1 | Fast, typed, auto-generated OpenAPI docs |
| Database | **SQLAlchemy 2.0.36**; **SQLite** in development, **PostgreSQL 16** in production (psycopg2 2.9.10) | No setup locally; robust in production |
| Auth | **JWT** (PyJWT 2.10.1), **bcrypt 4.2.1**, role-based access control | Admin / quality engineer / supervisor |
| Computer vision | **OpenCV 4.10** (headless), NumPy 2.2, Pillow 11 | Validation, preprocessing, features, heatmaps |
| Deep learning | **PyTorch 2.14.1 (CPU)**, torchvision 0.29.1, **ResNet-18** (ImageNet) | PatchCore feature extractor and classifier |
| ML methods | **PatchCore** anomaly detection, greedy k-center coreset, softmax classifier, Mann–Kendall trend test, p-charts | See section 5 |
| Frontend | **React 18.3**, React Router 6.26, **Vite 5.4**, **Tailwind CSS 3.4**, Recharts 2.15, lucide-react | Fast SPA, design system, charts |
| Testing | **pytest 8.3** (125 tests), httpx test client | Fully offline test suite |
| DevOps | **Docker**, Docker Compose, **Nginx**, **GitHub Actions** CI | Reproducible production stack |
| Cloud | **Azure for Students** VM (Ubuntu 24.04, Standard_B2s) for the backend; **Vercel** for the frontend over HTTPS | Free-tier friendly |
| Dataset | **MVTec AD**: 15 categories, 5,354 images, 73 defect types, pixel masks | The industry benchmark |

### Tech stack choices compared with the brief

| Brief lists | What we used | Why |
|---|---|---|
| Python, **FastAPI**, React.js / Next.js, **Tailwind**, **JWT**, **OpenCV**, **NumPy**, **Docker & Compose**, **Git + GitHub**, VS Code, **AWS / Azure** | ✅ Used as listed. The frontend is **React + Vite**: the brief says "React.js **/** Next.js", and a single-page app needs no server rendering. Cloud is **Azure**. | — |
| **TensorFlow** *and* **PyTorch** | **PyTorch** only | The brief lists both. One framework keeps the Docker image and memory small (it runs on a 4 GB server), and torchvision provides the pretrained ResNet-18 that PatchCore needs. |
| **CNN models** | **ResNet-18** CNN as the feature extractor for detection *and* classification | ✅ CNN-based, as asked |
| **YOLO** (object detection) | **PatchCore** anomaly detection, plus **defect boxes** taken from its heatmap | YOLO is *supervised*: it needs thousands of images with labelled boxes. MVTec AD's training split, like a real production line, has **only good parts**. PatchCore learns from good parts alone and still **finds and outlines** defects: 82% of real defects are hit by a predicted box, and pixel AUROC is 97.4%. Adding YOLO later, trained on boxes taken from the MVTec masks, is listed as future work. |
| **Defect segmentation models** | PatchCore **pixel-level anomaly maps**, shown over the ground-truth masks | Pixel AUROC is **97.4%** (the brief's segmentation requirement, without a separately trained network) |
| **Scikit-learn** | AUROC, average precision, cross-validation and the classifier written with **NumPy and PyTorch** | Fewer dependencies (pip downloads kept stalling on this network). Every metric has unit tests against known values. |
| **Pandas** | Python `csv` and NumPy | Reports are small, so a dataframe library wasn't needed |
| **PostgreSQL** + **MongoDB** | **PostgreSQL** in production, **SQLite** in development. Semi-structured data (defect regions, features, top-3 types) goes in **JSON columns**. | One relational database covers both kinds of data. A second database would add running cost without any benefit at this scale. |
| **Image augmentation pipeline** | Line-camera **simulation** that adds lighting gain and sensor noise | PatchCore's memory bank doesn't need training-time augmentation. The perturbations stress-test the detector the way a real camera would. |
| **Postman** | **Postman collection** (`docs/postman/`, all 39 endpoints, auto-login) **plus** Swagger UI at `/docs` and 125 pytest tests | ✅ |
| Optional logging & monitoring | `X-Response-Time` on every response, a slow-request log, health and readiness endpoints | ✅ |

**Size:** about 5,100 lines of Python (49 files) and about 4,000 lines of React (35 files).

---

## 4. The journey, step by step

### Milestone 1 (weeks 1–2): foundations
- Designed the architecture and the database schema (users, batches, inspection_images).
- **Login and roles:** JWT, bcrypt, and three roles, each enforced on every endpoint.
- **Image acquisition:** batch upload with **validation** (file type, size, corrupt, too small, blank, blur, exposure) and **duplicate detection** by SHA-256 hash.
- **MVTec AD integration:** downloaded the full 5.3 GB dataset and verified all 5,354 images. Built a loader that keeps every image's **ground-truth label and defect mask**.
- **Line camera simulation:** real dataset parts captured with lighting variation and sensor noise.
- **Dashboard,** then a full **UI redesign**: a dark "inspection console" style, a landing page with an animated scan-and-detect hero, a command palette and an image viewer.
- **First real-data surprise:** the blur check flagged **90% of real images** as blurry. I measured sharpness across all 15 categories and recalibrated it (measured at a fixed 512 px, threshold 8). Result: **0 false blur warnings** on all 5,354 images.

### Milestone 2 (weeks 3–4): image processing and defect detection
- **Preprocessing pipeline:** resize, noise removal (median, Gaussian, **bilateral**, NL-means), enhancement (**CLAHE** on LAB lightness, equalisation, gamma), sharpening, plus 9 measured features (noise σ, entropy, edge density and more).
- **Image quality reports:** statistics, histograms, outliers (median-based z-scores), recommendations and CSV export.
- **PatchCore detector** for all 15 products (section 5.1), trained on CPU at about 1 minute per category.
- **Prediction engine:** a background worker that stores the score, verdict, heatmap and defect boxes for each part.
- **Monitoring:** Inspection Monitor, Detection Models (with evaluation reports), Processing Lab.

### Milestone 3 (weeks 5–6): classification, severity and analytics
- **Defect-type classifier** for the 73 MVTec defect types, evaluated with **5-fold cross-validation**.
- **The brief's severity framework, exactly as specified,** with Low/Medium/High/Critical levels and the confidence < 70 → review rule.
- **Quality control:**
  - PASS, ACCEPT, REVIEW, REWORK or REJECT for each part
  - a **review queue** with an audit trail
  - a **lot disposition** for each batch against a 5% AQL
  - a printable **inspection report** with signature lines
- **Analytics:** defect Pareto, severity mix, a type × product heatmap, a production report, and **statistical process control** with 6 alert rules.
- **Simulated 10 days of production** (real MVTec parts through the real models) to prove that trend detection works. A worn-tool drift on the screw line was **caught days before the end**.
- **Fixes before Milestone 4:**
  - **Severity ran high**, because heatmaps overstate defect size. I fixed it with a per-product size calibration against the ground-truth masks.
  - **Users were logged out** on network blips.
  - **Orphaned files** were left behind on rolled-back imports.
  - **Library warnings:** dependency warnings were cleared.

### Milestone 4 (weeks 7–8): validation, optimisation, deployment, documentation
- **Validation script** over the full test split, measuring every metric in the brief (section 6).
- **Optimisation:**
  - batched inference
  - the classifier reuses the detection features (1.7× faster)
  - SQL-aggregate dashboards (5.8× more throughput)
  - route-level code splitting (the landing page downloads a third as much)
- **Production deployment:**
  - Docker images (CPU PyTorch, model weights built in, non-root)
  - Nginx and a production compose file
  - a backend that refuses to start with default secrets
  - CI on GitHub Actions
  - one-command Azure, AWS and VM scripts
- **Documentation:** technical docs, a user guide, a generated API reference, a deployment guide, a demo script and a 15-slide presentation.

### After Milestone 4: polish and go-live
- **UI refresh:**
  - **light and dark mode**, with the whole palette in CSS variables and contrast measured against WCAG AA
  - a circular-reveal theme switch
  - page transitions, cursor spotlight effects and scroll reveals
  - an **interactive severity calculator** on the landing page
  - keyboard shortcuts, and confetti when the review queue is cleared
- **Went live:** backend on **Azure for Students**, frontend on **Vercel** (HTTPS), with Vercel proxying `/api` to Azure.
- **Infrastructure kept cheap:** the server is switched off between demos ([SETUP.md](SETUP.md)).
- **Mentor workflow:** a week-by-week push calendar for the evaluation repo ([COMMIT.md](COMMIT.md)).

---

## 5. How it works

### Architecture
```
Browser ──HTTPS──► Vercel (React SPA) ──/api proxy──► Azure VM: Nginx ─► FastAPI ─► PostgreSQL
                                                              │
                                                              ├─ inspection worker: PatchCore → classifier → severity → decision
                                                              ├─ storage: images, heatmaps, masks, thumbnails
                                                              └─ models: 15 detectors + 15 classifiers
```

### 5.1 Defect detection: PatchCore
1. An ImageNet **ResNet-18** turns each image (224 px) into a 28×28 grid of **384-dimensional patch features** (layers 2 and 3, each averaged over its 3×3 neighbourhood).
2. Patches from **defect-free** training images go into a **memory bank**, thinned to 2% by greedy k-center **coreset** selection (about 1,600 patches).
3. For a new image, each patch's distance to its nearest normal patch gives the **anomaly heatmap**, and the largest distance gives the **image score**.
4. **Thresholds are calibrated without seeing any defects:**
   - image threshold = mean + 3σ of the scores of good images held back from training
   - pixel threshold = 99.9th percentile of those images' heatmap pixels
5. Anomalous pixels are grouped into **defect boxes**. The score is normalised to 0–100, with 50 as the threshold.

### 5.2 Classification
- A **multinomial logistic-regression** classifier runs on PatchCore's own features: the 16 most anomalous patches, the global mean and 3 anomaly statistics.
- It needs **no second CNN pass**.
- Its probability is the type confidence.

### 5.3 Severity (the brief's formula)
`Severity = 0.30·Size + 0.25·Location + 0.25·Type + 0.20·Confidence`

| Sub-score | How it's calculated |
|---|---|
| **Size** | The defect area, **calibrated against the ground-truth masks** (log-linear fit for each product), on a log scale |
| **Location** | A critical-zone profile for each product (centre, periphery or uniform) |
| **Type** | A seriousness table covering all 73 defect types |
| **Confidence** | √(detection certainty × type probability) |

Levels: **Critical** 80–100 → REJECT · **High** 60–79 → REWORK · **Medium** 40–59 → REVIEW · **Low** 0–39 → ACCEPT · confidence < 70 → REVIEW.

### 5.4 Trend monitoring (SPC)
A **p-chart** of the defect rate per batch for each product line, with 3σ limits. Six rules raise alerts:
1. a point beyond 3σ
2. 2 of 3 points beyond 2σ
3. 7 points in a row above the average
4. 6 points rising
5. a **Mann–Kendall** trend test (p < 0.01)
6. a cluster of critical defects

---

## 6. Results (measured, not targets)

### Detection: full MVTec AD test split (1,725 images, 15 products)
| Metric | Result |
|---|--:|
| **mAP** (mean average precision) | **98.9%** |
| Image AUROC / pixel AUROC | 96.7% / 97.4% |
| Precision / recall / F1 (mean) | 98.4% / 82.2% / 88.3% |
| Detection accuracy (pooled) | 84.3% |
| **False defect detection rate** | **3.2%** (15 of 467 good parts) |
| Real defects hit by a predicted region | 82.0% |
| Best categories (image AUROC) | bottle, hazelnut and leather: **100%** |

### Classification and severity
| Metric | Result |
|---|--:|
| Defect type accuracy, 72 types (5-fold CV) | **82.7%** |
| Accuracy when the model is confident (≥ 70%, about 80% of parts) | **89.5%** |
| Size error after calibration (held-out) | ×3.31 → **×1.55** |
| **Inspection automation rate** (flagged parts decided without a person) | **86.6%** |

### Speed and system
| Metric | Result |
|---|--:|
| Full inspection pipeline (900 px images, laptop CPU) | 199 → **118 ms/image** (1.7×) |
| Batch list with 8 concurrent users | 947 → **163 ms** |
| Landing-page JavaScript | 740 → **250 KB** |
| Dashboard while a batch is inspected | 61 ms p50 |
| Automated tests | **125 passing**, including a 30-endpoint × 3-role permission matrix |

The full reports are [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md) and [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

---

## 7. Problems I hit and how I solved them

| Problem | What I did |
|---|---|
| The blur check flagged 90% of real images | Measured sharpness over every category and recalibrated it at a fixed scale, bringing false warnings to **0%** |
| The brief's example says 88, but its formula gives 90.15 | Implemented the formula exactly, documented the discrepancy, and wrote a unit test for it |
| pip downloads stalled on this network | Downloaded the packages with resumable `curl`, then installed offline |
| Low recall on subtle defects | Kept the honest good-only threshold (3.2% false alarms) and **routed uncertain parts to human review** instead of guessing |
| The classic control-chart rules missed a stair-step drift | Added the **Mann–Kendall** trend test, which caught the screw drift early |
| Severity skewed high because heatmaps overstate size | Calibrated size against ground-truth masks: ×3.31 → ×1.55 error, held-out |
| The benchmark showed about 2 s for *every* request | Windows resolves `localhost` to IPv6 first. Switched to `127.0.0.1`. |
| The dashboard was slow with many users | Replaced loading every row with SQL aggregate queries: **5.8× more throughput** |
| The image viewer was trapped inside the page after adding animations | A filled CSS transform made `<main>` the anchor for fixed overlays. Animations now use fill-mode `backwards`. |
| Light mode failed contrast for the status colours | Measured contrast and deepened the colours to meet WCAG AA |
| Azure student subscription: region restricted, small sizes blocked | Scanned the allowed regions and deployed in India South Central (Standard_B2s) |
| Azure CLI SSH key bug (space in the Windows username) | Used a dedicated key and passed its contents directly |
| The private repo couldn't be cloned on the server | The deploy uploads the code from the laptop over SSH |

## 8. Honest limitations
- **Subtle defects** (screw, grid, pill, capsule) have lower recall at the conservative threshold.
- **Logical defects**, such as `cable_swap`, are missed by patch-based detection because each patch looks normal on its own.
- The classifier learned from MVTec's test-split defects, the only labelled ones available. The reported accuracy is cross-validated, so it's honest, but live predictions on those same images are optimistic.
- **Location profiles** are engineering assumptions; a real plant would draw critical zones for each part.
- **Trend demos use simulated history** (real parts and real models, with back-dated timestamps).

## 9. What I'd do next
- Per-line threshold tuning from reviewer feedback (an active-learning loop)
- A global or semantic model to catch logical defects
- A task queue (Celery with Redis) and a GPU for scale
- Live camera integration (RTSP or GigE)

## 10. What I learned
- Unsupervised anomaly detection, and why it suits manufacturing
- Calibrating thresholds and sizes honestly, and cross-validation
- Building explainable ML products, with human-in-the-loop design
- Statistical process control, including when the classic rules fail
- Full-stack engineering: FastAPI, SQLAlchemy, React, Tailwind
- Performance work: batching, SQL aggregation, code splitting
- Production DevOps: Docker, Nginx, CI, cloud deployment on a budget
- Writing documentation that people and AI agents can act on

## 11. How it was built
I built this project with AI pair-programming support from **Claude Code**. Commits carry `Co-Authored-By` lines. I directed the work milestone by milestone and checked results on the real dataset and in the browser. The decisions and trade-offs are documented throughout the repository.

## 12. Where to find everything
| Need | File |
|---|---|
| Milestone write-ups | [MILESTONE_1.md](MILESTONE_1.md) · [MILESTONE_2.md](MILESTONE_2.md) · [MILESTONE_3.md](MILESTONE_3.md) · [MILESTONE_4.md](MILESTONE_4.md) |
| Technical deep-dive | [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md) |
| Using the app | [docs/USER_GUIDE.md](docs/USER_GUIDE.md) |
| API | [docs/API_REFERENCE.md](docs/API_REFERENCE.md) · [Postman collection](docs/postman/) |
| Results | [docs/VALIDATION_REPORT.md](docs/VALIDATION_REPORT.md) · [docs/PERFORMANCE.md](docs/PERFORMANCE.md) |
| Deploying / switching on and off | [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) · [SETUP.md](SETUP.md) |
| Mentor push calendar | [COMMIT.md](COMMIT.md) |
| Demo and presentation | [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) · [docs/presentation/](docs/presentation/VisionInspect_AI_Presentation.html) |
