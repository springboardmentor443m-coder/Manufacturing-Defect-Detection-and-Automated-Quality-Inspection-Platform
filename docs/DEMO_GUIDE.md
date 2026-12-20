# Mentor demo guide

## Start locally

Build the frontend with `cd frontend; npm ci; npm run build`. From `backend`, set a unique `SUPERVISOR_EMAIL` and `SUPERVISOR_PASSWORD`, then run `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. Open <http://127.0.0.1:8000>. The extracted MVTec dataset and saved model artifacts are local and excluded from Git; a fresh checkout has only the synthetic demo model until models are trained.

## Five-minute walkthrough

1. Register an engineer. Show the dashboard and select **New inspection**.
2. Select **demo-metal**, run a synthetic **good** sample and then a **crack** sample. Open each result to show PASS/REVIEW/FAIL, measured processing time, boxes, heatmap, coarse mask, severity and recommendation. The synthetic sample is for workflow demonstration, not MVTec accuracy.
3. Upload a real MVTec image after selecting its matching category if the local trained models are installed. Explain that some categories miss defects and refer to [EVALUATION.md](EVALUATION.md).
4. Show inspection history, filtering, analytics, model management and CSV report. The numbers come from saved records. Images and records survive an app restart with the same data directory.
5. Sign in as the supervisor, review an inspection with a note, and show the changed final decision and audit event. Engineer accounts cannot change final decisions or manage users.
6. Show `/docs` for API contracts and [VALIDATION.md](VALIDATION.md) for executed checks.

## Repeatable checks

From `backend`: `python -m unittest discover -s tests -v`, `python -m app.category_smoke ../datasets/mvtec_anomaly_detection`, and `python -m app.load_test`. The category check needs the downloaded dataset and saved 15 models. Both smoke scripts use temporary SQLite data and do not modify the main inspection history.

## What to say about limits

This is a functioning local prototype. It does not have a physical factory camera, a hosted endpoint, or factory acceptance validation. The model can miss defects or flag good items, especially for `metal_nut`, `screw`, and `transistor`; quality decisions need human review in a real process. The defect class score is uncalibrated and chooses only among known MVTec labels. Docker/PostgreSQL files are supplied but their live runtime was not verified on this machine.
