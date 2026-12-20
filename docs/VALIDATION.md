# Verification performed

## Build checks
- React/Vite production build succeeded.
- FastAPI startup succeeded with SQLite.

## Automated backend integration tests (6 passing)
1. Authentication, duplicate email handling, invalid credentials, supervisor-only user endpoints.
2. Normal/defective synthetic image processing; weighted severity, access control, supervisor quality review, image access, analytics and CSV.
3. Mixed valid/invalid batch image validation, invalid category/source, more than 10 files, missing model and missing inspection rejection.
4. A temporary synthetic dataset organized in the MVTec AD folder convention, model training, save, and real test-set metric calculation.
5. Separate defect classifier training and validation, model metadata persistence, sign-in throttling, and audit records.
6. Backward-compatible feature variants and 8-pixel patch model shape.

## Category and concurrency checks

- `python -m app.category_smoke ../datasets/mvtec_anomaly_detection`: all 15 categories loaded through the API; one good and one defect sample each yielded 30 saved inspections. All four image variants were retrieved for every inspection. Several samples were misclassified; see [EVALUATION.md](EVALUATION.md).
- `python -m app.load_test`: synthetic demo image via FastAPI TestClient and isolated SQLite. Concurrent requests: 1/1, 2/2 and 5/5 succeeded; 0 errors. Mean response times on the final run were 114.2 ms, 103.0 ms and 193.6 ms; process working set was 147.5, 148.3 and 149.0 MB after each stage. All 8 inspection rows and 32 image rows persisted, with distinct IDs. Inspection history and an image remained available after restarting the application lifecycle. This is a short local check, not a sustained production benchmark.
- All 15 saved MVTec models were re-evaluated to record image AUROC alongside existing metrics. The models were not retrained or promoted based on these test results.

## Browser smoke tests
- `python -m app.browser_smoke` launched the local app with temporary SQLite data and the already installed headless Chrome. It exercised the login and registration forms, logout, dashboard, new synthetic crack inspection, history, analytics, reports and CSV button, model page, mobile viewport and supervisor team page. No browser runtime errors were observed.
- A prior manual browser pass opened an inspection result with localization and heatmap and checked the responsive mobile menu. Batch upload and camera capture are covered at API or UI-code level but were not automated end to end in Chrome.

## Not verified
- Several category results are poor, so no industrial accuracy claim is made. The official test set was reused for exploratory candidate comparisons; a new independent set is needed for unbiased model selection.
- PostgreSQL configuration is supplied; runtime database testing was with SQLite.
- Docker Compose configuration parses, but the Docker daemon was unavailable for an image build or live container validation. Hosted deployment, physical camera integration and sustained network load testing remain unverified.
- Image-level classifier scores and rule-based region labels require product-specific validation. The coarse patch mask is not high-resolution segmentation.
