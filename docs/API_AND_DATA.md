# API and stored data

## Architecture

The React/Vite frontend calls the FastAPI service over `/api`. The service validates the image and account, loads the selected category's saved patch kNN model, preprocesses to 256×256, scores image patches, groups active patches into regions, assigns heuristic severity and a quality recommendation, then saves the result and four image variants. The optional random forest classifier assigns an image-level label from that category's known MVTec defect types. SQLite stores the local demo state; PostgreSQL is an optional configured backend. The frontend is served from `frontend/dist` by FastAPI after `npm run build`.

## Endpoints

FastAPI generates the full request/response schema at `/docs` and `/openapi.json`. All `/api` routes except health, register and login require `Authorization: Bearer <token>`. A supervisor account is provisioned on first startup from `SUPERVISOR_EMAIL` and `SUPERVISOR_PASSWORD`; registration creates an engineer.

| Route | Purpose |
|---|---|
| `GET /api/health` | App and database mode |
| `POST /api/register`, `POST /api/login`, `GET /api/me` | Accounts and session |
| `GET /api/models` | Installed model artifacts and evaluation metadata |
| `POST /api/inspect` | Multipart `category`, `source` (`upload` or `camera`), 1–10 `files`; returns per-file results and errors |
| `POST /api/demo/{kind}` | Synthetic `good`, `scratch`, `crack`, `contamination`, `dent` |
| `GET /api/inspections`, `GET /api/inspections/{id}` | Engineer's records or all records for supervisor |
| `GET /api/inspections/{id}/image/{variant}` | Protected `original`, `marked`, `heatmap`, `segmentation` JPEG |
| `GET /api/analytics`, `GET /api/report.csv` | Record-derived summary and CSV |
| `GET /api/users`, `PATCH /api/users/{id}`, `GET /api/audit` | Supervisor-only team and audit |
| `PATCH /api/inspections/{id}/review` | Supervisor-only final decision and note |

SQLite is the default database in `backend/data`; `VISION_DATA` changes the data directory. `DATABASE_URL` or PostgreSQL environment variables select PostgreSQL. The main tables are `users` (account and password hash), `inspections` (owner, file, category, time, JSON model result and review), `inspection_images` (four image variants as BLOBs), `model_registry` (evaluation JSON), and `audit_events` (role and review changes). Model `.joblib` files are stored under `data/models`, not in the database. The dataset, saved models, database and secrets are excluded from Git. Back up the data directory and model artifacts together for a local installation.

The API's model `decision` is the algorithm output; `effective_decision` reflects a supervisor override. `confidence` and defect-class `score` are heuristics or uncalibrated values, not probabilities. Image masks are coarse patch maps; the model does not provide pixel-level segmentation accuracy.
