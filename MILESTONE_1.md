# Milestone 1 (Weeks 1 & 2): Project Initialization, Design & Core Setup

**Project:** VisionInspect AI, a platform for manufacturing defect detection and quality inspection
**Branch:** `milestone-1`

---

## 1. Requirements from the brief and where each one is done

| # | Milestone 1 requirement | Status | Where |
|---|---|:-:|---|
| 1 | Define quality inspection workflows and project objectives | ✅ | [docs/architecture.md](docs/architecture.md) (request flow), this file |
| 2 | Design the system architecture and database schema | ✅ | [docs/architecture.md](docs/architecture.md), `backend/app/models.py` |
| 3 | Create UI wireframes and plan the workflows | ✅ | Built as working React pages (section 4) |
| 4 | Set up the frontend and backend environments | ✅ | `backend/` (FastAPI), `frontend/` (React + Vite + Tailwind), `docker-compose.yml` |
| 5 | Implement authentication and role-based access | ✅ | `backend/app/core/security.py`, `core/deps.py`, `routers/auth.py`, `routers/users.py` |
| 6 | Load the MVTec AD dataset | ✅ | `backend/app/services/mvtec.py`, `routers/dataset.py`, [docs/dataset.md](docs/dataset.md) |
| 7 | Build the image upload workflow and inspection dashboard | ✅ | `routers/batches.py`, `routers/dashboard.py`, `frontend/src/pages/*` |

### Evaluation criteria for Milestone 1 (Week 2)

| Criterion | Status |
|---|:-:|
| Project initialization and architecture setup completed | ✅ |
| Authentication and image upload workflows implemented | ✅ |
| Inspection dashboard functional | ✅ |
| Dataset integration and preprocessing completed | ✅ Dataset integration and image validation and quality checks are done. The full preprocessing pipeline (noise removal, enhancement, feature extraction) is planned for Milestone 2, as the brief schedules it. |

---

## 2. Modules from the brief covered so far

### Module 1: User Management ✅
- Three roles: **Admin**, **Quality Engineer** and **Factory Supervisor**. The brief asks for quality engineer and factory supervisor accounts; Admin is added so someone can manage those accounts.
- Login with email and password. It returns a **JWT** that is valid for 8 hours.
- Passwords are hashed with **bcrypt**.
- **Role-based access control** is defined in one place, `core/deps.py`:
  - `can_manage_users`: Admin only
  - `can_inspect`: Admin and Quality Engineer (upload, import, camera, delete)
  - `can_view`: all roles (dashboard, batches, images)
- An admin account is created automatically on first start so the platform can be bootstrapped.
- Admins can create users, change their roles, and disable or re-enable accounts. Disabled users can't log in.
- Admins can't demote or disable their own account, so the platform can't be locked out by mistake.
- Email addresses are matched without regard to letter case, and duplicate emails are rejected.

### Module 2: Image Acquisition ✅
- **Product image upload:** drag and drop several files (up to 100 per batch, 15 MB each) and tag them with a product category and a batch name.
- **Camera integration simulation:** a virtual production-line camera captures N frames of a product. The user sets the share of defective parts, and each frame gets a small lighting change and sensor noise, the way a real camera would.
- **Batch image processing:** every upload, import or capture creates a **batch**. Each batch has a status (`open`, `processing` or `completed`) and counts of valid, warning and rejected images.
- **Image validation** (`services/image_validation.py`):
  - **Reject:** unsupported file type, file too large, corrupt or undecodable file, resolution below 64 px, or a blank image with no content
  - **Warning:** blurry (low sharpness), very dark, or overexposed
  - **Metrics stored for every image:** width, height, channels, file size, sharpness, brightness and contrast
- **Duplicate detection:** each file is identified by its SHA-256 hash, so the same image is never stored twice.
- Rejected images are kept for the audit trail but marked `skipped`, so they won't be sent to the model.

### MVTec AD dataset integration ✅
- Reads the official MVTec AD folder layout: `category/train/good`, `category/test/<defect>` and `category/ground_truth/<defect>/*_mask.png`.
- Summarizes each category: the number of good training images, good test images and defective test images, plus a count for each defect type.
- Imports images into the platform with their **ground-truth label** (`good` or the defect type) and **defect mask**. These are needed to evaluate the model in Milestone 2.
- `scripts/make_sample_dataset.py` generates a small **synthetic dataset in the MVTec layout**: a metal disc part with scratch, crack and hole defects, all with masks. You can use it until the 4.9 GB real dataset is downloaded, and the tests use it too.

### Module 7: Inspection dashboard (Milestone 1 part) ✅
- KPI cards: images captured, number of batches, images waiting for inspection, and images rejected at validation.
- Charts: images captured per day over the last 14 days, a validation breakdown (valid, warning, rejected) and images per product category.
- A ground-truth label breakdown for images that came from the dataset.
- A table of recent batches with links to each batch.

---

## 3. REST API (Swagger docs at `/docs`)

| Method | Endpoint | Role | Purpose |
|---|---|---|---|
| POST | `/api/auth/login` | public | Log in with email and password and get a JWT |
| GET | `/api/auth/me` | any | Get the current user's details |
| GET | `/api/users` | admin | List users |
| POST | `/api/users` | admin | Create a user |
| PATCH | `/api/users/{id}` | admin | Change a user's role, name or password, or enable/disable them |
| POST | `/api/batches/upload` | admin, engineer | Upload images as a new batch (multipart form) |
| GET | `/api/batches` | any | List batches, with optional `category` and `source` filters |
| GET | `/api/batches/{id}` | any | Get a batch with all its images and their metrics |
| PATCH | `/api/batches/{id}/status` | admin, engineer | Change a batch's status |
| DELETE | `/api/batches/{id}` | admin, engineer | Delete a batch and its files |
| GET | `/api/images/{id}/file` | any | Get the stored image |
| GET | `/api/images/{id}/mask` | any | Get the ground-truth defect mask (dataset images only) |
| GET | `/api/dataset` | any | Summarize the MVTec AD categories found on disk |
| POST | `/api/dataset/import` | admin, engineer | Import dataset images as a labelled batch |
| POST | `/api/camera/capture` | admin, engineer | Run the camera simulation |
| GET | `/api/dashboard/stats` | any | Get the dashboard numbers |
| GET | `/api/health` | public | Health check |

---

## 4. Frontend pages (React 18 + Vite + Tailwind CSS + Recharts)

| Page | Visible to | What it does |
|---|---|---|
| **Login** | everyone | Sign in with email and password |
| **Dashboard** | all roles | KPI cards, charts and recent batches |
| **Upload Images** | admin, engineer | Drag-and-drop batch upload with an accepted/rejected/duplicate summary |
| **Dataset & Camera** | admin, engineer | MVTec category table, dataset import form and camera simulation form |
| **Inspection Batches** | all roles | Batch list filtered by source or category |
| **Batch detail** | all roles | Image grid with validation filter chips. Clicking an image shows its metrics, any warnings, and the ground-truth mask next to it |
| **Users** | admin | Create users, change roles inline, and enable or disable accounts |

The navigation and routes hide pages a role can't use. The backend also enforces the same rules on every request, so hiding pages isn't the only protection.

---

## 5. Database schema

The tables are `users`, `batches` and `inspection_images`. [docs/architecture.md](docs/architecture.md) lists every column.
- In local development the app uses **SQLite**, so it runs with no setup. Docker Compose runs **PostgreSQL 16**.
- Tables planned for Milestones 2 and 3: `defect_predictions`, `severity_assessments` and `quality_decisions`.

---

## 6. DevOps and tooling

- `docker-compose.yml`: PostgreSQL, backend and frontend, with persistent volumes for the database and stored images
- `backend/Dockerfile` and `frontend/Dockerfile`
- `backend/.env.example` lists every configuration setting
- `.gitignore` excludes the virtualenv, `node_modules`, the local database, uploaded images and the dataset

## 7. Automated tests (`backend/tests/`)

There are 20 pytest tests:
- **Auth and roles:** wrong password, missing token, admin-only user management, duplicate email, disabled user can't log in, admin can't demote themselves
- **Validation:** valid image, wrong file type, corrupt file, blank image, tiny image, blur warning
- **Upload:** a mixed batch of 2 valid images and 1 corrupt file, duplicate re-upload rejected, supervisor can view but not upload
- **Dataset:** category summary, import keeps labels and masks, re-importing the same images is rejected
- **Camera:** captures the requested number of frames, unknown category returns 404
- **Dashboard:** the stats add up

> ⚠️ **Not yet run.** The dependencies haven't been installed on this machine, so neither the tests nor `npm run build` have been run. Run `pip install -r requirements.txt && pytest` in `backend/` and `npm install && npm run dev` in `frontend/` to check everything.

---

## 8. File inventory

```
.gitignore
README.md
MILESTONE_1.md
docker-compose.yml
docs/architecture.md
docs/dataset.md
backend/requirements.txt
backend/Dockerfile
backend/.dockerignore
backend/.env.example
backend/app/main.py                    app setup, CORS, table creation, admin seeding
backend/app/db.py                      SQLAlchemy engine/session
backend/app/models.py                  User, Batch, InspectionImage + enums
backend/app/schemas.py                 Pydantic request/response models
backend/app/core/config.py             settings (env-driven)
backend/app/core/security.py           bcrypt + JWT
backend/app/core/deps.py               current-user + role guards
backend/app/routers/auth.py
backend/app/routers/users.py
backend/app/routers/batches.py
backend/app/routers/dataset.py
backend/app/routers/dashboard.py
backend/app/services/image_validation.py
backend/app/services/ingest.py
backend/app/services/mvtec.py
backend/scripts/make_sample_dataset.py
backend/tests/conftest.py
backend/tests/test_auth.py
backend/tests/test_inspection.py
frontend/package.json, vite.config.js, tailwind.config.js, postcss.config.js, index.html, Dockerfile
frontend/src/main.jsx, App.jsx, api.js, auth.jsx, index.css
frontend/src/components/ui.jsx
frontend/src/pages/Login.jsx, Dashboard.jsx, Upload.jsx, Batches.jsx, BatchDetail.jsx, Dataset.jsx, Users.jsx
```

---

## 9. Next: Milestone 2 (Weeks 3 & 4)

- Image preprocessing pipeline: resizing and normalization, noise removal, contrast enhancement and feature extraction
- An image quality analysis report
- Training a defect detection model on MVTec AD: an anomaly-detection model trained on the good images (PatchCore or an autoencoder), plus YOLO to locate defects
- An inference worker that processes `pending` images and stores results in `defect_predictions`
- Inspection monitoring dashboards that compare predictions with the ground-truth labels
