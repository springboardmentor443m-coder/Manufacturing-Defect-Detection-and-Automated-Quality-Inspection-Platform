# Project status and remaining work

## Implemented and verified locally

| Area | Current state |
|---|---|
| User management | Engineer registration, JWT sign-in, supervisor provisioning and role controls; failed sign-in throttling; role and review audit events. Covered by integration tests. |
| Acquisition and inspection | Validated single/batch upload, camera file capture and synthetic simulation; preprocessing, anomaly scoring, boxes, heatmap, coarse mask, quality measurements, severity, and pass/fail/review decisions. Covered by integration tests and a real MVTec image check. |
| Dataset and models | All 15 MVTec categories present locally, trained using normal images, and evaluated on separate test images. Image AUROC and mask IoU are recorded. Fourteen categories have image-level defect type classifiers with held-out validation. Toothbrush has one defect class, so multi-class classification is unavailable. Exploratory alternatives for metal_nut were measured but did not meet the quality and speed trade-off for promotion. |
| Analytics and reports | Record-based dashboard, history, CSV, model evaluation page, processing and inspection response times. Production frontend build succeeds. |
| Persistence | SQLite locally; inspection images, model metadata and audit events in the database; model artifacts on disk. |
| Validation | Six backend integration tests pass; a 30-image API smoke check exercises all 15 saved models and all saved image variants; 1, 2 and 5 simultaneous local requests succeeded with intact SQLite records. Frontend production build passes. |
| Deployment files | Dockerfile, Compose, PostgreSQL service, persistent volumes, health checks, and environment template. Compose configuration parses. |

## Work still required for a production deployment

1. **Improve model quality.** Several categories have low anomaly F1 or mask IoU; `metal_nut` measured 33.9% F1 and 1.7% mask IoU. Isolation Forest and three locally feasible patch variants were tried without a trustworthy overall improvement. New, independent defect images and product-specific review are required before automated rejection can be trusted.
2. **Validate containers and PostgreSQL live.** Docker Desktop's daemon was unavailable on this laptop, so no Docker build or running PostgreSQL test was performed. Run the Compose stack, repeat the API tests against PostgreSQL, and verify health checks and volume persistence.
3. **Optional hosted deployment.** The application runs locally without cloud credits. A public endpoint needs a selected host, credentials and deployment approval; no hosted endpoint has been created.
4. **Validate production images and throughput.** Site-specific lighting, products, defect labels and acceptance rules are unavailable. The local 1/2/5 request check does not establish factory throughput. Measure latency, false rejection and missed defects with those samples.
5. **Improve defect interpretation.** The image-level classifier only chooses among known MVTec labels and has an uncalibrated score. Region labels, severity location weights and the coarse mask need product-specific annotations and review.

See [EVALUATION.md](EVALUATION.md) for measured results and [VALIDATION.md](VALIDATION.md) for executed checks. The source directory is a standalone workspace without a `.git` repository; submission uses a separate checkout of the `sivasankar-rachamadugu` branch.
