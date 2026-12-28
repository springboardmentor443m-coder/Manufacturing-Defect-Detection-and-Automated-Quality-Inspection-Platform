# Tanisha's Presentation Guide — VisionInspect AI

## One-line introduction

> VisionInspect AI is an end-to-end manufacturing quality-inspection platform that detects product defects, localizes them with heatmaps, classifies the defect type, calculates severity, and supports human quality decisions.

## Presentation plan

Use this order for a 10–12 minute walkthrough:

1. Problem and objective — 45 seconds
2. Architecture and Python pipeline — 90 seconds
3. Live website walkthrough — 6 minutes
4. Results and validation — 2 minutes
5. Limitations and future work — 45 seconds

## 1. Opening: problem and objective

Say:

> Manual manufacturing inspection is slow, expensive, and inconsistent. A defect may be missed because of operator fatigue or changing production conditions. My solution is a computer-vision platform that automates the first inspection stage while keeping a human in the loop for uncertain cases.

Show:

- Landing page
- Project title and objective
- Severity calculator, if available

Explain that the system is designed for industrial visual inspection using the MVTec AD benchmark dataset.

## 2. Explain the actual Python pipeline

Show this flow on paper or on the architecture slide:

```text
Image upload or MVTec import
        ↓
Validation and preprocessing
        ↓
PatchCore anomaly detection
        ↓
Anomaly score, heatmap and defect regions
        ↓
Defect-type classifier
        ↓
Severity scoring and confidence check
        ↓
PASS / REJECT / MANUAL REVIEW
        ↓
Reports, analytics and trend monitoring
```

Say:

> The notebooks were used for experimentation and analysis. They are not required to run the final application. The production pipeline is implemented in Python under `backend/app` and `backend/scripts`.

Important Python files to mention:

| File | Purpose |
|---|---|
| `backend/app/main.py` | Starts the FastAPI application and registers the API routers |
| `backend/app/services/inspection.py` | Runs inference on individual images and batches |
| `backend/app/ml/service.py` | Loads models, trains detectors/classifiers, and performs predictions |
| `backend/app/ml/patchcore.py` | PatchCore anomaly-detection implementation |
| `backend/app/services/preprocessing.py` | Resize, denoising, CLAHE, sharpening, and edge processing |
| `backend/app/services/severity.py` | Explainable severity calculation |
| `backend/scripts/train_detector.py` | Reproducible detector-training script |
| `backend/scripts/train_classifier.py` | Reproducible defect-classifier training script |
| `backend/tests/` | Automated backend and milestone tests |

The reproducible training commands are:

```bash
cd backend
python scripts/train_detector.py
python scripts/train_classifier.py
```

The application command is:

```bash
uvicorn app.main:app --reload
```

## 3. Website walkthrough

### A. Landing page

Show:

- Hero section
- Results/counting section
- Severity calculator

Say:

> The landing page explains the business problem and shows how the platform turns a model score into an operational quality decision. The severity calculator follows the same scoring logic used by the backend.

### B. Login and roles

Show:

- Login screen
- Overview/dashboard after login

Say:

> The application supports three roles: administrator, quality engineer, and factory supervisor. Authentication uses JWTs, passwords are hashed, and API routes apply role-based permissions.

Do not show or say any password during the presentation. Retrieve live credentials separately when needed.

### C. Dashboard / Overview

Show:

- Total inspections
- Pass/fail counts
- Defect rate
- Recent batches
- Production status cards

Say:

> The dashboard gives a quick operational view of inspection activity. It is intended for a supervisor or quality manager who needs the current production picture without opening every image.

### D. MVTec Dataset and image import

Show:

1. Open the MVTec Dataset page.
2. Select a product such as `bottle` or `screw`.
3. Import a test batch.

Say:

> MVTec AD provides normal and defective industrial images with ground-truth labels and masks. The importer keeps the category and labels so the prediction can later be compared with the known result.

### E. Batch inspection

Show:

1. Open the imported batch.
2. Click **Run inspection**.
3. Show the progress/status change.

Say:

> The backend processes the batch in chunks. It loads the detector for the product category, generates predictions, saves the heatmap and prediction record, and updates the batch status so the frontend can display progress.

Technical point:

> The final inference path is `backend/app/services/inspection.py`; it is not a notebook execution.

### F. Image result page

Show one inspected image and point to:

- Original image
- Heatmap overlay
- Defect bounding regions
- Anomaly score and threshold
- Defect type
- Confidence
- Severity level
- PASS, REJECT, or REVIEW decision
- Ground-truth mask if available

Say:

> PatchCore compares the image features with the memory bank learned from good products. Areas that differ strongly are shown in the heatmap. The classifier then predicts the most likely defect type, and the quality module combines the evidence into an explainable decision.

### G. Severity scoring

Explain:

| Component | Weight | Meaning |
|---|---:|---|
| Defect size | 30% | How much of the product is affected |
| Defect location | 25% | Whether the defect is in a critical product zone |
| Defect type | 25% | Whether the defect is structural, functional, or cosmetic |
| Confidence | 20% | How certain the detector and classifier are |

Say:

> The result is not a black-box label. Each severity result has contributing factors. If confidence is below the review threshold, the system sends the part to a person instead of making an unsafe automatic decision.

### H. Inspection report

Show:

- Lot disposition
- Pass/reject summary
- Inspection report
- Print or export view

Say:

> The report turns individual predictions into a quality record for the batch. It includes the lot verdict, defect counts, severity information, and traceable inspection details.

### I. Review Queue

Show:

- A low-confidence result
- Review action or sign-off
- Final human decision

Say:

> Human review is intentional. The model assists the quality engineer, but uncertain predictions are not silently accepted. The review action is recorded for traceability.

### J. Camera simulator

Show:

- Benchmark camera page
- Select a category such as `screw`
- Capture or inspect a frame

Say:

> This is a benchmark simulator using MVTec images. It demonstrates the same inspection workflow for sequential camera frames; it is not being presented as a physical factory camera installation.

### K. Defect analytics and production report

Show:

- Defect Pareto chart
- Severity distribution
- Trend/control chart
- Production report
- CSV export if available

Say:

> Analytics converts image-level predictions into production information: yield, failure rate, top defect types, severity mix, and changes over time. The supervisor can identify a worsening line before the problem becomes large.

### L. Processing Lab

Show:

- Original image
- Denoised image
- CLAHE-enhanced image
- Sharpened image
- Edge map
- Measured feature changes

Say:

> This module makes preprocessing visible. Engineers can compare noise, contrast, sharpness, and edge information instead of applying image operations blindly. The implementation is in `backend/app/services/preprocessing.py`.

### M. Models page

Show:

- Select a category, such as `cable` or `bottle`
- Detector metrics
- Classifier metrics
- Inference time if displayed

Say:

> Each product category has its own detector because the normal appearance and defect patterns differ between products. The metrics shown here are generated by the Python training and validation scripts and stored as model evidence.

## 4. Results to present

Use the committed validation documents and model JSON files as the source of truth. The headline results currently documented are:

| Result | Value |
|---|---:|
| Detection coverage | 15 MVTec product categories |
| Detection mAP | 98.9% |
| False defect detection rate | 3.2% |
| Inspection automation rate | 86.6% |
| Defect-type classification | 82.7% cross-validated accuracy |
| Inspection speed | 118 ms/image on CPU at the documented benchmark setting |
| Automated tests | 125 |

Say:

> These results are benchmark results on MVTec and should not be interpreted as a guarantee for every real factory environment. Lighting, camera position, product variation, and unseen defect types can change performance.

When showing a model result, explain all four items:

1. What dataset/category was evaluated?
2. What metric is being shown?
3. Was it detection, localization, or classification?
4. What limitation remains?

Example:

> This metric is for the `cable` category on the MVTec test split. The detector performs strongly on visible surface defects, but a logical defect such as `cable_swap` may be difficult when the pixels look normal. That limitation is documented rather than hidden.

## 5. Testing and deployment explanation

If asked how the application is run, say:

> The backend is a FastAPI Python service, the frontend is React, and both can run locally or in Docker. The deployment scripts support a cloud VM, but the application logic remains the same Python API and model services.

Show, if requested:

```bash
cd backend
pytest
```

Then show the API health/readiness endpoint and the Docker Compose files. Do not display secrets, passwords, private keys, or `.env` files.

## 6. Limitations and future work

Say:

> The current system is a strong benchmark and prototype platform. The next steps would be collecting factory-specific images, calibrating thresholds for each camera and production line, adding more real-time camera integrations, monitoring model drift, and retraining from reviewed samples.

## 7. Closing statement

> The main contribution is not only a defect model. It is the complete inspection workflow: image acquisition, validation, anomaly localization, defect classification, severity scoring, human review, reporting, and production analytics in one platform.

## Questions you may be asked

### Why PatchCore?

> It can learn from mostly good samples, which matches manufacturing conditions where defective examples are rare and new defect types appear over time.

### Are the notebooks the application?

> No. They document experimentation. The application and reproducible pipeline are implemented in Python under `backend/app` and `backend/scripts`.

### How does the system avoid unsafe automatic decisions?

> It combines anomaly evidence with classifier confidence. Low-confidence cases are routed to manual review, and the review decision is stored.

### Can the model detect every defect?

> No. Performance depends on the product category, image quality, training distribution, and whether the defect is visually observable. Those limitations are reported with the validation results.

### Is the camera page connected to a real factory camera?

> The current page is a clearly labelled benchmark simulator using MVTec images. A real camera adapter is a future integration point.

### What is the difference between training and inference?

> Training is performed by `train_detector.py` and `train_classifier.py`. Inference is performed by the FastAPI services when a user runs an inspection from the website.

## Final demo checklist

- Backend readiness endpoint is healthy.
- Frontend loads before the presentation.
- A previously imported and inspected batch is available as backup.
- One normal image and one defective image are ready.
- Results page, report, analytics, and model metrics are open in separate tabs.
- Do not display passwords, tokens, `.env` files, or private SSH keys.
- Keep the notebooks in the appendix/research explanation, not as the main application flow.
