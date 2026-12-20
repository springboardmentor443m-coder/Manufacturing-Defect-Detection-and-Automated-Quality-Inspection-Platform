# Project architecture and milestone mapping

## Data flow
```mermaid
flowchart LR
    A[Quality engineer / supervisor] --> B[React dashboard]
    B -->|JWT + upload| C[FastAPI REST API]
    C --> D[Validate and acquire image]
    D --> E[OpenCV resize + denoise]
    E --> F[Color and texture patch features]
    F --> G[Per-category kNN anomaly detector]
    G --> H[Heatmap and localization]
    H --> I[Defect categorization and severity]
    I --> J[Quality decision rules]
    J --> K[(SQLite or PostgreSQL)]
    H --> L[(Image and model storage)]
    K --> M[Reports and quality analytics]
    M --> B
    N[MVTec train/good] --> O[Train and calibrate]
    O --> L
    L --> G
```

## Seven modules in the project statement

| Module | Implemented | Remaining validation / improvement |
|---|---|---|
| User management | Registration, JWT login, engineer and supervisor access, role changes | SSO, rate limiting, organizational isolation for production |
| Image acquisition | Upload, batch (up to 10), mobile file capture, synthetic camera simulation, image validation | Physical camera/PLC integration |
| Image processing | Resize, denoise, color & edge/texture features, quality statistics | Product-specific normalization, augmentation and ROI handling |
| Defect detection | Trainable unsupervised kNN anomaly model, MVTec category training/evaluation, localized patch regions, heatmap and coarse mask | Improve weak category results; compare a stronger method and benchmark object detection if appropriate |
| Defect classification | Rule-based region labels plus an optional trained, held-out validated image-level defect classifier; severity and heuristic confidence | Calibrate classifier scores and validate region-level labels against dedicated annotations |
| Quality control | Pass/fail/review decision, recommendations, supervisor decision override with note, audit trail | Product-specific decision thresholds |
| Analytics | Real record counts, decision distribution, trends, defect breakdown, processing latency, CSV exports, model evaluation page | Production load tests, advanced root-cause analysis |

## Severity framework
Per defect, each input is scored on a 0–100 scale.

```
severity = size * 0.30 + location * 0.25 + type * 0.25 + confidence * 0.20
```

- Critical: 80–100
- High: 60–79.99
- Medium: 40–59.99
- Low: 0–39.99

With the statement's example (85, 90, 95, 92), exact arithmetic yields **90.15**, not the stated 88. Both classify as Critical. This implementation follows the weights and thresholds; confidence below 70 triggers manual review unless a high-confidence critical defect already requires rejection. A high-confidence High defect fails; Medium requires review; Low generally passes subject to cosmetic confirmation. Product quality specialists must validate these defaults.

## Milestone delivery plan

### Weeks 1–2
- Architecture, database schema (users and inspections) and dashboard UI.
- Backend/React initialization, authentication, roles, upload, batch inspection.
- Synthetic dataset generated automatically; obtain real MVTec AD and train the appropriate category.

### Weeks 3–4
- Preprocessing, image quality analysis and patch feature extraction.
- Model training, held-out normal score calibration and defect predictions.
- Localization, heatmaps, monitoring and report generation.

### Weeks 5–6
- Defect category heuristics, weighted severity score, recommendations, supervisor review.
- Analytics dashboard and CSV reports.
- Improve classification by training on independent labeled examples; review the location scoring with your mentor.

### Weeks 7–8
- Run automated tests and measure on real MVTec test split; report all metrics honestly.
- Optimize thresholds and benchmark stronger models (CNN/YOLO/segmentation where labels are available).
- Docker and PostgreSQL configuration provided; run locally, then deploy to approved AWS/Azure infrastructure if requested.
- Prepare final demonstration, technical report and mentor-approved submission.

## Schema

`users(id PRIMARY KEY, name, email UNIQUE, password, role)`

`inspections(id PRIMARY KEY, user_id FOREIGN KEY, filename, category, created_at, source, result JSON text, final_decision, review_note, reviewed_by FOREIGN KEY, reviewed_at)`

`model_registry(category PRIMARY KEY, metadata JSON text, updated_at)`

`audit_events(id PRIMARY KEY, created_at, actor_id FOREIGN KEY, action, target_id, detail JSON text)`

`inspection_images(inspection_id FOREIGN KEY, variant, data BLOB/BYTEA, PRIMARY KEY (inspection_id, variant))`

The result JSON includes original prediction, detected boxes, defect labels/scores, recommendations and image quality measures. The database holds re-encoded originals, box overlays, heatmaps and coarse masks; legacy images stored on disk remain readable. Models are stored separately. Do not load untrusted joblib files.

## Evaluation guidance

- Distinguish anomaly detection metrics from pass/fail operational decisions.
- Use the MVTec official train/test structure, not the test images for training or fitting thresholds.
- Accuracy, precision, recall, F1, confusion matrix, image AP, false-positive/negative rates, mask IoU and mean model time are implemented. Results are displayed per category in Model management.
- Image AP is **not** object-detection mAP. To report detection mAP, derive ground-truth bounding boxes and evaluate IoU-matched predictions at specified thresholds; do not invent it.
- Measure actual throughput and concurrent response time with representative images and workloads; the prototype does not make claims about industrial-scale execution.
- MongoDB, TensorFlow/PyTorch, YOLO, U-Net, industrial integrations and cloud load balancing are examples in the larger architecture; this implementation selects PostgreSQL and a CPU-friendly scikit-learn model rather than using every named tool.
