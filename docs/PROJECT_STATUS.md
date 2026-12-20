# Project status and remaining work

## Implemented and verified locally

| Area | Current state |
|---|---|
| User management | Engineer registration, JWT sign-in, supervisor provisioning and role controls; failed sign-in throttling; role and review audit events. Covered by integration tests. |
| Acquisition and inspection | Validated single/batch upload, camera file capture and synthetic simulation; preprocessing, anomaly scoring, boxes, heatmap, coarse mask, quality measurements, severity, and pass/fail/review decisions. Covered by integration tests and a real MVTec image check. |
| Dataset and models | All 15 MVTec categories present locally, trained using normal images, and evaluated on separate test images. Fourteen categories have image-level defect type classifiers with held-out validation. Toothbrush has one defect class, so multi-class classification is unavailable. |
| Analytics and reports | Record-based dashboard, history, CSV, model evaluation page, processing and inspection response times. Production frontend build succeeds. |
| Persistence | SQLite locally; inspection images, model metadata and audit events in the database; model artifacts on disk. |
| Deployment files | Dockerfile, Compose, PostgreSQL service, persistent volumes, health checks, and environment template. Compose configuration parses. |

## Work still required for a production deployment

1. **Improve model quality.** Several categories have low anomaly F1 or mask IoU; `metal_nut` measured 33.9% F1 and 1.7% mask IoU. A lightweight Isolation Forest comparison was worse. A stronger representation and threshold study must be validated on independent images before automated rejection can be trusted.
2. **Validate containers and PostgreSQL live.** Docker Desktop's daemon was unavailable on this laptop, so no Docker build or running PostgreSQL test was performed. Run the Compose stack, repeat the API tests against PostgreSQL, and verify health checks and volume persistence.
3. **Deploy to an approved cloud environment.** An AWS or Azure account, chosen service, domain, HTTPS setup, and permission to create resources are needed. The local files are deployment-ready inputs, but no cloud endpoint has been created.
4. **Validate production images and throughput.** Site-specific lighting, products, defect labels and acceptance rules are unavailable. Measure concurrent inspections, latency, false rejection and missed defects with those samples.
5. **Improve defect interpretation.** The image-level classifier only chooses among known MVTec labels and has an uncalibrated score. Region labels, severity location weights and the coarse mask need product-specific annotations and review.

See [EVALUATION.md](EVALUATION.md) for measured results and [VALIDATION.md](VALIDATION.md) for executed checks. The source directory is a standalone workspace without a `.git` repository; submission uses a separate checkout of the `sivasankar-rachamadugu` branch.
