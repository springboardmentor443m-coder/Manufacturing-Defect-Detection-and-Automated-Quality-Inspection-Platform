# VisionInspect AI
**Manufacturing Defect Detection & Quality Inspection System** — Infosys Springboard internship implementation.

VisionInspect AI is a CPU-friendly, full-stack prototype built from the supplied internship project statement. It provides product image inspection, anomaly localization, quality decisions, reports, and role-controlled analytics.

## Quick start (Windows / PowerShell)
Prerequisites: Python 3.12 or 3.13, Node.js 20+ (for rebuilding the UI), Git. This project was validated locally with Python 3.13. Run these commands in the extracted project folder.

```powershell
cd backend
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:SUPERVISOR_EMAIL = "supervisor@example.com"
$env:SUPERVISOR_PASSWORD = "choose-your-unique-password"
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000** after building the frontend once with the commands below. Local working copies may already contain `frontend/dist`, but generated builds are excluded from Git. Register a quality engineer account or log in as the supervisor created by the environment variables. Supervisor provisioning happens on first startup; changing the variable later does not reset an existing user's password. Do not use the example password in production.

If PowerShell prevents activating the virtual environment, run `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` and `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000` instead.

For Linux/macOS: use `python3.12 -m venv .venv`, `source .venv/bin/activate`, and `export SUPERVISOR_EMAIL=...` and `export SUPERVISOR_PASSWORD=...`.

### Rebuild or develop the frontend
From the project root:
```bash
cd frontend
npm ci
npm run build
```
Restart the backend after the first build so it mounts the production UI. For development, run `npm run dev` in the frontend terminal and the backend on port 8000 in a separate terminal; open http://localhost:5173.

### Try a complete demo
1. Sign in or register as an engineer.
2. Go to **New inspection**, choose a product model, and upload one or more images. Alternatively, click a synthetic sample under **Camera simulation**.
3. Open the completed result. Inspect the original, localization and anomaly heatmap.
4. Review detected region types, severity, image quality and model recommendation.
5. Open **Analytics** and **Reports**. Records are persisted and figures are calculated from those records, not fabricated.
6. Log in as a supervisor to see all inspections, set final decisions with notes, and manage team roles.

Camera capture uses the device's file capture capability when supported; the simulation uses generated metal samples. In browsers that do not support capture it opens a file picker. There is no physical factory camera integration.

## MVTec AD: train your own inspection model
The official dataset is excluded from Git. This workspace has an extracted copy at `datasets/mvtec_anomaly_detection`; other installations must obtain it from MVTec under its license. The directory has this structure:

```
datasets/mvtec_anomaly_detection/
  metal_nut/
    train/good/*.png
    test/good/*.png
    test/scratch/*.png
    test/.../*.png
    ground_truth/scratch/*_mask.png
```

Stop the backend, then from `backend/` with the virtual environment active:

```bash
python -m app.train ../datasets/mvtec_anomaly_detection metal_nut
```

This trains a per-category anomaly model exclusively from good training samples, saves `data/models/metal_nut.joblib`, then evaluates on the independent test set. Results include accuracy, precision, recall, F1, a confusion matrix, image average precision, image AUROC, false-positive and false-negative rates, mask IoU, processing time, and training time. Metrics are saved to `data/models/metal_nut.json` and the model registry in the database. They appear on the **Model management** page after refresh.

For a different product, use its category folder name. At least 5 good training images are required; up to 180 are sampled deterministically for CPU/memory limits. Calibrating thresholds, training stronger models and manually checking results are important for real deployment.

Re-evaluation only:

```bash
python -m app.train ../datasets/mvtec_anomaly_detection metal_nut --evaluate-only
```

Train the optional image-level defect type classifier after anomaly evaluation:

```bash
python -m app.train ../datasets/mvtec_anomaly_detection metal_nut --classifier-only
```

MVTec provides defect type labels in its test folders, not a separate defect training split. This command uses a stratified 75/25 split of those labeled defect images. The held-out 25% is used only for classifier validation. The classifier predicts a known type for an image with detected anomalies; its score is uncalibrated and does not change the quality decision. Categories with only one defect type cannot support a multi-class evaluation.

**Model limitations:** The demonstration model is trained on synthetic metal plates. The anomaly detector is an unsupervised k-nearest-neighbor patch model, not YOLO or a CNN. An optional image-level defect classifier is trained separately on labeled MVTec images; region labels remain simple image-feature rules, not validated class predictions. Size approximates image area, location uses a central-zone proxy and detection confidence is a heuristic threshold-distance score, not a calibrated probability. Localization is at 16×16-pixel patch granularity on a resized 256×256 image. It can overestimate defect size. Adapt those features and critical-zone masks to your real products. The system requires validation before use in physical product rejection or any safety-critical setting.

The real MVTec results in [docs/EVALUATION.md](docs/EVALUATION.md) show substantial variation across categories. The saved binary anomaly mask is coarse (16 by 16 pixel patches on a 256 by 256 image). Treat model confidence as a heuristic score, not a calibrated probability.

## Backend
- FastAPI REST API, OpenCV preprocessing (Gaussian denoising, resizing), NumPy/Pillow feature and image processing, SciPy connected components, scikit-learn patch model.
- SQLite by default for a simple local setup; PostgreSQL supported using `DATABASE_URL` or PostgreSQL environment variables. Inspection images, model evaluations and supervisor audit events are persisted in the database.
- JWT sessions, PBKDF2 password hashing, protected images, role-based permissions and supervisor review.
- API docs: http://127.0.0.1:8000/docs

## Docker + PostgreSQL
Install Docker Desktop (or Docker Engine + Compose). From project root copy `.env.example` to `.env`, replace **all** secret/password values with random strong values, then:

```bash
docker compose up --build -d
docker compose logs -f app
```

Open http://localhost:8000. PostgreSQL stores users, inspections and images; a named volume stores model files. Use HTTPS, proper secret management, backups, and a non-public database before a cloud rollout. The app is packaged for Docker but Docker and AWS/Azure deployment were not executed in the build environment.

To train a MVTec model with Docker, mount the extracted dataset inside the application container (e.g. add `./datasets:/datasets:ro` under the app volumes in a local Compose override), then:
```bash
docker compose exec app python -m app.train /datasets/mvtec_anomaly_detection metal_nut --models /data/models
```

## Tests
```bash
cd backend
python -m unittest discover -s tests -v
python -m app.category_smoke ../datasets/mvtec_anomaly_detection
python -m app.load_test
python -m app.browser_smoke
```
The automated suite uses a temporary database and synthetic images to check authentication, authorization, image uploads, anomaly localization, scoring, supervisor decisions, report generation and dataset-folder training/evaluation. The category smoke script requires the local MVTec dataset and all saved models; it checks the API workflow for all 15 categories. The load script checks 1, 2 and 5 simultaneous local requests and SQLite persistence. The browser script uses an already installed Chrome. These checks do not validate industrial model accuracy or sustained production throughput.

## Troubleshooting

- **PowerShell refuses `Activate.ps1`:** call `.\.venv\Scripts\python.exe` directly for install, training and server commands.
- **Page loads without UI:** run `npm ci` and `npm run build` in `frontend`, then restart the backend. The built UI is ignored by Git.
- **Only `demo-metal` appears:** MVTec data and trained `.joblib` artifacts are excluded from Git. Place the dataset in `datasets/mvtec_anomaly_detection` and train each category with the CLI above. Restart the backend after adding models.
- **Supervisor cannot sign in:** `SUPERVISOR_EMAIL` and `SUPERVISOR_PASSWORD` create the account on first startup of a new database. Changing them later does not reset an existing password.
- **Port 8000 is occupied:** stop the other server or use another `--port`; open that port in the browser.
- **Low model accuracy:** inspect the measured category confusion matrix in Model management and [EVALUATION.md](docs/EVALUATION.md). The prototype's threshold and coarse patch features cannot guarantee defect detection on real products.

## Repository structure
```
backend/app/       FastAPI, auth, database, inspection model and training
backend/tests/     Automated integration tests
frontend/src/      React pages, styles, UI and API client
docs/              Architecture, milestones and submission instructions
Dockerfile         Multi-stage Docker build
docker-compose.yml PostgreSQL and application containers
.env.example       Environment variable template
```

Read [DEMO_GUIDE.md](docs/DEMO_GUIDE.md) for the presentation walkthrough, [API_AND_DATA.md](docs/API_AND_DATA.md) for endpoints and storage, [FREE_DEPLOYMENT.md](docs/FREE_DEPLOYMENT.md) for a zero-cost demo option, [PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for verified work and remaining deployment tasks, [EVALUATION.md](docs/EVALUATION.md) for measured MVTec results, [IMPLEMENTATION.md](docs/IMPLEMENTATION.md) for the mentor's milestone mapping, and [GITHUB_SUBMISSION.md](docs/GITHUB_SUBMISSION.md) for the personal-branch workflow.

## Contributing

Follow the mentor's [personal-branch rules](docs/CONTRIBUTING.md). Keep submissions on your own branch; do not push to main.
