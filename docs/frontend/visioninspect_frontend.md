# VisionInspect AI — Phase 5F React Frontend Architecture & Integration Guide

> **Controlled Internal Prototype Notice:**
> - **Authentication & RBAC:** NOT implemented on either backend (Phase 5E) or frontend (Phase 5F). Do **not** expose this UI to untrusted networks or public internet traffic.
> - **Quality Control Policies:** Shipped policies in `configs/quality/` default to unconfigured tolerances (`policy_configured: false`), so backend inspections return `UNDECIDED` (`QC_POLICY_UNCONFIGURED`) until organizational tolerances are approved and configured.
> - **Paginated History API:** Backend currently exposes `GET /inspections/{inspection_id}` and `GET /analytics/overview`, without a paginated `GET /inspections` list endpoint.

---

## 1. Frontend Architecture Overview

The VisionInspect AI frontend (`frontend/`) is a strict-mode React + TypeScript Single Page Application (SPA) bundled with Vite. Business logic and HTTP transport are strictly separated from presentational components:

- **`types/api.ts`**: Immutable TypeScript interfaces mirroring backend Pydantic schemas (`InspectionResponse`, `AnalyticsOverviewResponse`, `ModelsCatalogResponse`, `ErrorResponse`).
- **`services/apiClient.ts`**: Centralized HTTP client handling environment base URL resolution, `X-Request-ID` correlation, structured JSON error decoding (`ApiError`), multipart `FormData` upload boundary preservation, and binary `Blob` image retrieval with `image/*` validation.
- **`services/{inspectionService,analyticsService,modelService}.ts`**: Domain API modules mapped directly to the five FastAPI endpoints.
- **`hooks/`**: Reusable async data fetching (`useAsyncResource`) and backend connectivity + model availability context (`BackendStatusProvider`, `useBackendStatus`).
- **`components/`**: Layout shell (`AppShell`), accessible status indicators (`StatusBadge`, `DispositionBadge`, `LifecycleBadge`), model availability table (`ModelAvailabilityPanel`), separated model evidence (`ModelEvidenceSection`), QC explanation (`QCEvaluationCard`), artifact blob gallery with zoom (`ArtifactGallery`), and error states (`ErrorBanner`, `ErrorBoundary`).

---

## 2. Technology Stack & Rationale

| Technology | Choice | Reason |
|---|---|---|
| UI Library | React `^18.3.1` + React DOM | Component model, strict TypeScript ergonomics, clean lifecycle hooks for `AbortController` and `URL.revokeObjectURL`. |
| Language | TypeScript `^5.6.3` (`strict: true`) | Compile-time alignment with FastAPI/Pydantic response contracts. |
| Build Tool | Vite `^5.4.11` | Fast ES-module dev server, clean `VITE_*` env injection, lean production build. |
| Routing | `react-router-dom` `^6.28.0` | Clean URL routing (`/`, `/inspections/new`, `/inspections/:inspectionId`, `/inspections/history`, `*`). |
| Icons | `lucide-react` `^0.460.0` | Accessible crisp industrial icons always paired with semantic text labels. |
| Styling | Vanilla CSS design tokens (`styles/tokens.css`, `styles/app.css`) | Zero extra runtime bloat, predictable enterprise contrast, `prefers-reduced-motion` support, full keyboard focus rings. |
| Testing | Vitest + React Testing Library + `jsdom` | Fast, deterministic component, form validation, API client, and UI state tests. |

---

## 3. Directory Structure

```text
frontend/
├── .env.example
├── .gitignore
├── eslint.config.js
├── index.html
├── package.json
├── package-lock.json
├── tsconfig.json
├── tsconfig.app.json
├── tsconfig.node.json
├── vite.config.ts
├── vitest.config.ts
└── src/
    ├── main.tsx
    ├── app/
    │   ├── App.tsx
    │   └── router.tsx
    ├── components/
    │   ├── analytics/CountBreakdownCard.tsx
    │   ├── common/{ErrorBoundary,StateFeedback,StatusBadge}.tsx
    │   ├── inspection/ModelAvailabilityPanel.tsx
    │   ├── layout/AppShell.tsx
    │   └── results/{ArtifactGallery,ModelEvidenceSection,QCEvaluationCard}.tsx
    ├── hooks/{useAsyncResource,useBackendStatus}.ts(x)
    ├── pages/{DashboardPage,NewInspectionPage,InspectionResultsPage,InspectionHistoryPage,NotFoundPage}.tsx
    ├── services/{apiClient,analyticsService,inspectionService,modelService,sessionHistory}.ts
    ├── styles/{tokens,app}.css
    ├── test/{setup,fixtures,apiClient.test,AppAndNavigation.test,DashboardPage.test,NewInspectionPage.test,InspectionResultsPage.test,InspectionHistoryPage.test}.ts(x)
    ├── types/api.ts
    └── utils/{formatters,validation}.ts
```

---

## 4. Installation

From the repository root:

```powershell
cd frontend
npm install
```

Node `>= 20` (tested on `v24.11.0`, `npm 11.6.1`) is recommended. Do **not** install packages globally.

---

## 5. Development Startup

Start both the FastAPI backend and Vite development server cleanly in separate terminals.

### Terminal 1 — FastAPI Backend
Set `DATABASE_URL` to a running PostgreSQL instance (`postgresql+asyncpg://...`), then launch Uvicorn:

```powershell
$env:DATABASE_URL="postgresql+asyncpg://user:pass@localhost:5432/visioninspect"
uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

*(Note: `GET /models` works even when `DATABASE_URL` is unset, whereas `POST /inspections`, `GET /inspections/{id}`, `GET /inspections/{id}/overlay`, and `GET /analytics/overview` require an initialized database and return `503 ERR_DATABASE_UNAVAILABLE` otherwise.)*

### Terminal 2 — Frontend Dev Server

```powershell
cd frontend
Copy-Item .env.example .env -ErrorAction SilentlyContinue
npm run dev
```

Frontend serves at `http://localhost:5173` (or `http://127.0.0.1:5173`).

---

## 6. Production Build & Preview

```powershell
cd frontend
npm run typecheck
npm run lint
npm test
npm run build
```

Generated static assets land in `frontend/dist/`. Preview locally:

```powershell
npm run preview
```

Preview binds to `http://localhost:4173`.

---

## 7. Environment Configuration

Configured via `frontend/.env` (see `frontend/.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `VITE_API_BASE_URL` | `http://localhost:8000` | Base URL of the VisionInspect AI FastAPI server (must **not** include secrets). |

---

## 8. Backend Connectivity & CORS

- `BackendStatusProvider` queries `GET /models` on startup and on manual **Check API** action in the header, reporting `API Connected (<protocol>)` or `API Unreachable`.
- Minimal CORS support was enabled in `src/core/config.py` (`CORS_ALLOW_ORIGINS`, defaulting to `http://localhost:5173`, `http://127.0.0.1:5173`, `http://localhost:4173`, `http://127.0.0.1:4173`) and `src/api/app.py` (`CORSMiddleware` exposing `X-Request-ID`, `X-Artifact-SHA256`, and `X-Artifact-Type` without wildcard credentials).
- Every frontend request generates or propagates `X-Request-ID`, displayed safely inside error banners for backend log correlation.

---

## 9. API Endpoint Integration

| Endpoint | Frontend Consumer | Notes |
|---|---|---|
| `GET /models` | Header status indicator, `DashboardPage`, `NewInspectionPage` | Authoritative source of categories, `supported_modes`, SHA-256 verification status, and calibrated thresholds. |
| `GET /analytics/overview` | `DashboardPage` | Supports optional `category`, `start_date`, `end_date` ISO UTC query params. Handles empty results and `503 ERR_DATABASE_UNAVAILABLE`. |
| `POST /inspections` | `NewInspectionPage` | Sends multipart `FormData` (`image`, `category`, `model_mode`) without hardcoding `Content-Type` header. Navigates to `/inspections/{inspection_id}` on `201`. |
| `GET /inspections/{inspection_id}` | `InspectionResultsPage`, `InspectionHistoryPage` | Retrieves full inspection record, separate PatchCore/U-Net evidence, QC decision, and artifact metadata. |
| `GET /inspections/{inspection_id}/overlay` | `ArtifactGallery` | Requests PNG/JPEG bytes per `artifact_type` as `Blob`, validates `image/*` MIME, creates `URL.createObjectURL`, and revokes URLs cleanly on unmount/switch. |

---

## 10. Inspection Workflow

1. Navigate to **New Inspection** (`/inspections/new`).
2. Choose **Product Category** (`bottle`, `metal_nut`, `tile`) and **Inference Mode** (`dual`, `patchcore`, `unet`). Unavailable modes reported by `GET /models` are disabled automatically with the safe backend verification error.
3. Drop or pick a `.png`, `.jpg`, or `.jpeg` file (`<= 15 MB`). Client preflight checks format, size, and non-emptiness; backend remains authoritative for pixel decode and dimensions (`16–4096`).
4. Click **Run Quality Inspection** -> awaits synchronous `POST /inspections` -> routes to `/inspections/{inspection_id}`.

---

## 11. Model Availability Handling

- `NewInspectionPage` and `ModelAvailabilityPanel` treat `GET /models` as authoritative.
- If a category/mode reports `available: false` or `verified: false`, the corresponding radio option is disabled and shows the safe `verification_error` without fabricating readiness.

---

## 12. Result Visualization

- **QC Decision (`QCEvaluationCard`)**: Displays exact backend `disposition` (`PASS`, `REVIEW`, `REWORK`, `REJECT`, `UNDECIDED`), `policy_configured`, `reason_codes`, evaluated/triggered/skipped rules, `explanation`, and `warnings`. `UNDECIDED` displays an explicit neutral policy notice.
- **Model Evidence (`ModelEvidenceSection`)**: Renders PatchCore and U-Net cards side by side in `dual` mode without averaging scores. PatchCore scores explicitly display `(Euclidean k-NN distance, not probability)`. U-Net displays predicted defect pixels, area percentage, connected component count, calibrated threshold, and bounding-box geometry table.
- **Visual Gallery (`ArtifactGallery`)**: Renders tabs strictly for the artifacts returned by the backend (`composite_visualization`, `unet_bbox_overlay`, `patchcore_heatmap`, `unet_probability_map`, `unet_binary_mask`, `original_image`), supports side-by-side comparison against the original image, and includes an accessible modal zoom dialog.

---

## 13. Known Limitations

1. **No Paginated Inspection History Endpoint:** Backend currently provides single-ID lookup (`GET /inspections/{id}`) and aggregate counts (`GET /analytics/overview`), not `GET /inspections?page=...&limit=...`. `InspectionHistoryPage` transparently provides direct UUID lookup plus an in-memory current-tab session index (never persisted to `localStorage` and cleared on reload).
   - *Proposed minimal future backend endpoint:* `GET /inspections?page=1&page_size=20&category=&disposition=&lifecycle_status=` returning `{ items: InspectionSummary[], total: int, page: int, page_size: int }`.
2. **No Authentication / RBAC:** Deferred beyond Phase 5F; unsafe for unauthenticated public deployment.
3. **Unconfigured QC Policies:** Default backend policies in `configs/quality/` yield `UNDECIDED` (`QC_POLICY_UNCONFIGURED`) until organizational tolerances are approved.
4. **Database Requirement for Execution & Analytics:** Running `/inspections` and `/analytics/overview` requires a reachable PostgreSQL database (`DATABASE_URL` with `postgresql+asyncpg://`), except in SQLite-backed backend integration tests.

---

## 14. Troubleshooting

- **`API Unreachable` / Network error:** Confirm Uvicorn is running on the URL matching `VITE_API_BASE_URL` and that your browser origin (`http://localhost:5173`) is present in backend `CORS_ALLOW_ORIGINS`.
- **`503 ERR_DATABASE_UNAVAILABLE`:** Set `DATABASE_URL=postgresql+asyncpg://...` in backend environment before starting Uvicorn.
- **`504 ERR_INFERENCE_TIMEOUT`:** CPU inference exceeded backend `INFERENCE_TIMEOUT_SEC` (default `5.0s`); increase `INFERENCE_TIMEOUT_SEC` or verify CPU load, then retry.
- **Missing overlay images:** Ensure `ARTIFACT_STORE_ROOT` is writable by FastAPI and matches persisted inspection artifact keys.
