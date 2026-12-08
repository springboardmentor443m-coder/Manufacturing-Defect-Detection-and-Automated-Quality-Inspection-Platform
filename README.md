# VisionInspect AI – Full-stack starter

A starter application for the AI-powered manufacturing defect detection and automated quality inspection platform.

## Included
- React + Vite + Tailwind CSS frontend
- Industrial dashboard with sidebar navigation
- Dashboard, Products, New Inspection, Inspection History, Defect Management,
  Quality Control, Analytics & Reports, User Management, Notifications, Settings
- Demo data clearly labelled as demo; no AI inference is performed
- FastAPI backend with modular routers
- PostgreSQL configuration through environment variables
- SQLAlchemy models for users, products, inspections, defects and audit logs
- Image upload endpoint with file validation
- Severity scoring service based on the project specification
- Placeholder inspection service for later PatchCore/U-Net integration

## Requirements
- Node.js 20.19+ or 22.12+
- Python 3.10+
- PostgreSQL 14+
- VS Code (recommended)

## 1. Backend setup (PowerShell)
Open a terminal in `backend`:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env` and set your PostgreSQL username/password:
`DATABASE_URL=postgresql+psycopg://postgres:YOUR_PASSWORD@localhost:5432/visioninspect_db`

Create the database in pgAdmin Query Tool:
```sql
CREATE DATABASE visioninspect_db;
```

Run the API:
```powershell
uvicorn app.main:app --reload
```
API docs: http://127.0.0.1:8000/docs

The backend creates the starter tables on startup. For a real deployment, replace
`create_all` with Alembic migrations and add production security settings.

## 2. Frontend setup
Open another terminal in `frontend`:

```powershell
npm install
npm run dev
```
Open the URL printed by Vite (usually http://localhost:5173).

## 3. Demo mode and AI integration
The dashboard currently uses demo records so the UI can be developed before model
integration. Uploading an image stores it in `backend/uploads`; the current inspection
endpoint returns a clearly marked `pending_ai_integration` response. It does not
pretend to run PatchCore or U-Net.

Later integration points:
- `backend/app/services/inspection_service.py`
- `backend/app/api/inspections.py`
- `backend/app/core/config.py`

Keep trained model files separate from frontend assets. The browser must call FastAPI;
it must never load `.pth` files directly.

## 4. Suggested next steps
1. Configure PostgreSQL and verify `/health`.
2. Connect the React login to real JWT authentication.
3. Implement password reset/email delivery.
4. Add Alembic migrations and role permissions.
5. Integrate the already-trained PatchCore and U-Net models when ready.
6. Add validated model confidence, thresholds, heatmaps and segmentation overlays.
7. Add PDF/CSV export and production deployment.

## Important
This is a development starter, not a production-ready factory control system.
Do not use demo results for real product acceptance/rejection decisions.
