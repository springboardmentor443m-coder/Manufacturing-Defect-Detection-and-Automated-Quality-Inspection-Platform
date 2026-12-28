# VisionInspect AI: API Reference

Generated from the OpenAPI schema by `backend/scripts/gen_api_docs.py`. Version 1.0.0.

The interactive docs (Swagger UI) are at `/docs` on a running backend, and the raw schema is at `/openapi.json`.

**Authentication:** `POST /api/auth/login` (form fields `username` = email and `password`) returns a JWT.
Send it as `Authorization: Bearer <token>`. Roles are **admin**, **quality engineer** and **factory supervisor**.

## Auth

| Method | Path | Access | Query params | Description |
|---|---|---|---|---|
| `POST` | `/api/auth/login` | public | — | OAuth2 password flow; `username` is the user's email. |
| `GET` | `/api/auth/me` | any role | — | Me |

## Dashboard

| Method | Path | Access | Query params | Description |
|---|---|---|---|---|
| `GET` | `/api/dashboard/stats` | any role | — | Stats |

## Dataset

| Method | Path | Access | Query params | Description |
|---|---|---|---|---|
| `POST` | `/api/camera/capture` | admin, quality engineer | — | Simulate a production-line camera capturing `count` parts of a product category. |
| `GET` | `/api/dataset` | any role | — | Dataset Summary |
| `POST` | `/api/dataset/import` | admin, quality engineer | — | Load MVTec AD images (with their ground-truth labels) into the platform as a batch. |
| `GET` | `/api/dataset/{category}/preview` | any role | `kind` | Thumbnail of one sample from a category: `good` or `defect`. |

## Detection

| Method | Path | Access | Query params | Description |
|---|---|---|---|---|
| `POST` | `/api/batches/{batch_id}/inspect` | admin, quality engineer | `rerun` | Inspect Batch |
| `GET` | `/api/dashboard/detection` | any role | `category` | Detection Stats |
| `GET` | `/api/images/{image_id}/heatmap` | any role | — | Image Heatmap |
| `GET` | `/api/models` | any role | — | List Models |
| `GET` | `/api/models/{category}` | any role | — | Model Detail |
| `POST` | `/api/models/{category}/train` | admin, quality engineer | — | Train Model |

## Health

| Method | Path | Access | Query params | Description |
|---|---|---|---|---|
| `GET` | `/api/health` | public | — | Liveness: the process is up. |
| `GET` | `/api/health/ready` | public | — | Readiness: database reachable, storage writable, models available. |

## Inspection

| Method | Path | Access | Query params | Description |
|---|---|---|---|---|
| `GET` | `/api/batches` | any role | `category`, `source`, `limit` | List Batches |
| `POST` | `/api/batches/upload` | admin, quality engineer | — | Upload one or more product images as a new inspection batch. |
| `DELETE` | `/api/batches/{batch_id}` | admin, quality engineer | — | Delete Batch |
| `GET` | `/api/batches/{batch_id}` | any role | — | Get Batch |
| `PATCH` | `/api/batches/{batch_id}/status` | admin, quality engineer | `new_status` | Set Batch Status |
| `GET` | `/api/images/{image_id}/file` | any role | — | Image File |
| `GET` | `/api/images/{image_id}/mask` | any role | — | Ground-truth defect mask (only for images imported from MVTec AD). |
| `GET` | `/api/images/{image_id}/thumb` | any role | — | 320px JPEG preview for grids (cached on disk). |

## Processing

| Method | Path | Access | Query params | Description |
|---|---|---|---|---|
| `GET` | `/api/images/{image_id}/pipeline` | any role | `resize`, `denoise`, `enhance`, `sharpen`, `clahe_clip`, `gamma` | Run the preprocessing pipeline on a stored image and return every stage + features before/after. |
| `GET` | `/api/processing/options` | any role | — | Options |
| `GET` | `/api/reports/quality` | any role | `batch_id`, `category` | Quality Report |
| `GET` | `/api/reports/quality.csv` | any role | `batch_id`, `category` | Quality Report Csv |

## Quality

| Method | Path | Access | Query params | Description |
|---|---|---|---|---|
| `GET` | `/api/analytics/defects` | any role | `category`, `days` | Defects |
| `GET` | `/api/analytics/spc` | any role | `category`, `last` | Spc |
| `GET` | `/api/batches/{batch_id}/report` | any role | — | Printable inspection report for one batch (lot). |
| `GET` | `/api/models/{category}/classifier` | any role | — | Classifier Metrics |
| `POST` | `/api/quality/assessments/{image_id}/review` | any role | — | Quality engineers and supervisors sign off parts held for manual review (or override a decision). |
| `GET` | `/api/quality/config` | any role | — | The rules in force — shown in the UI so every decision is explainable. |
| `GET` | `/api/quality/review-queue` | any role | `state`, `category` | Review Queue |
| `GET` | `/api/reports/production` | any role | `days`, `category` | Production |
| `GET` | `/api/reports/production.csv` | any role | `days`, `category` | Production Csv |

## Users

| Method | Path | Access | Query params | Description |
|---|---|---|---|---|
| `GET` | `/api/users` | admin | — | List Users |
| `POST` | `/api/users` | admin | — | Create User |
| `PATCH` | `/api/users/{user_id}` | admin | — | Update User |
